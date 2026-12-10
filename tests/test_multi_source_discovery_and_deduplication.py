from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models import Model
from pydantic_ai.models.function import AgentInfo, FunctionModel

from daily_reading_list import HarnessRunner
from daily_reading_list.cli import main
from daily_reading_list.config import ModelProfile
from daily_reading_list.digest_store import SqliteDigestStore
from tests.support import (
    FIXED_NOW,
    arxiv_entry,
    build_arxiv_atom_feed,
    extract_initial_user_prompt,
    write_workspace_configs,
)


@dataclass
class _StubCurationModel:
    scores_by_title: Mapping[str, int] = field(default_factory=dict)
    default_score: int = 8
    triage_batches: list[list[dict[str, Any]]] = field(default_factory=list)
    summarized_titles: list[str] = field(default_factory=list)

    def resolve(self, _profile: ModelProfile, _api_key: str) -> Model:
        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            prompt_data = json.loads(extract_initial_user_prompt(messages))
            output_tool = info.output_tools[0]

            if "candidate_papers" in prompt_data:
                candidates: list[dict[str, Any]] = prompt_data["candidate_papers"]
                if len(messages) == 1:
                    self.triage_batches.append(candidates)
                assessments = [
                    {
                        "paper_id": item["paper_id"],
                        "relevance_score": self.scores_by_title.get(
                            item["title"], self.default_score
                        ),
                        "matched_topic": item["candidate_topics"][0],
                        "rationale": f"Matched {item['title']} against Topic intent.",
                    }
                    for item in candidates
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
            self.summarized_titles.append(paper["title"])
            payload = {
                "brief": {
                    "takeaway": f"Takeaway for {paper['title']}: {paper['abstract']}"
                },
                "extended_summary": {
                    "problem_and_motivation": f"Motivation for {paper['title']}.",
                    "methodology_and_approach": "Controlled multi-source benchmark evaluation.",
                    "key_findings": f"Findings reported in {paper['source']}.",
                    "limitations_and_caveats": "Synthesized from Abstract Only.",
                    "topic_relevance": f"Directly advances {prompt_data['matched_topic']['name']}.",
                },
            }
            return ModelResponse(
                parts=[ToolCallPart(tool_name=output_tool.name, args=payload)]
            )

        return FunctionModel(respond)


def _run_harness_cli(
    workspace_dir: Path,
    *,
    transport: httpx.BaseTransport,
    stub_model: _StubCurationModel,
    argv: Sequence[str] = ("run",),
    now: datetime = FIXED_NOW,
) -> int:
    runner = HarnessRunner(
        workspace_dir=workspace_dir,
        env={"OPENAI_API_KEY": "sk-test"},
        http_transport=transport,
        model_resolver=stub_model.resolve,
        clock=lambda: now,
    )
    return main(argv, runner=runner)


def test_daily_run_ingests_openalex_europe_pmc_arxiv_and_rss_sources_with_filters_and_caps(
    tmp_path: Path,
) -> None:
    topics = [
        {
            "name": "Generative Materials & Biomolecules",
            "intent": "Flow matching and crystal diffusion for materials and biomolecular structures.",
            "keywords": ["flow matching", "crystal diffusion"],
            "exclude_keywords": ["cryptocurrency", "advertising"],
        }
    ]
    write_workspace_configs(
        tmp_path,
        settings={
            "max_papers_per_digest": 12,
            "min_relevance_score": 7,
            "per_source_candidate_limit": 2,
            "initial_lookback_days": 2,
            "mailto": "curator@university.edu",
            "rss_feeds": [
                "https://www.nature.com/nchem.rss",
                {
                    "name": "Physical Review Letters",
                    "url": "https://journals.aps.org/rss/recent/prl.xml",
                },
            ],
        },
        topics=topics,
    )

    openalex_requests: list[httpx.Request] = []
    epmc_requests: list[httpx.Request] = []
    arxiv_requests: list[httpx.Request] = []
    rss_requests: list[httpx.Request] = []

    openalex_payload = {
        "meta": {"count": 4, "page": 1, "per_page": 12},
        "results": [
            {
                "id": "https://openalex.org/W4390000000",
                "doi": "https://doi.org/10.1038/s41563-026-00000-0",
                "title": "Excluded Flow Matching for Cryptocurrency Markets",
                "publication_date": "2026-12-09",
                "authorships": [{"author": {"display_name": "Mallory Speculator"}}],
                "abstract_inverted_index": {
                    "Applies": [0],
                    "flow": [1],
                    "matching": [2],
                    "to": [3],
                    "cryptocurrency": [4],
                    "orderbooks.": [5],
                },
                "primary_location": {
                    "is_oa": False,
                    "landing_page_url": "https://www.nature.com/articles/s41563-026-00000-0",
                    "source": {"display_name": "Nature Materials"},
                },
                "open_access": {"is_oa": False, "oa_url": None},
            },
            {
                "id": "https://openalex.org/W4390000001",
                "doi": "https://doi.org/10.1038/s41563-026-01999-2",
                "title": "Riemannian Crystal Diffusion for Perovskite Lattices",
                "publication_date": "2026-12-09",
                "authorships": [
                    {"author": {"display_name": "Linus Pauling"}},
                    {"author": {"display_name": "Dorothy Hodgkin"}},
                ],
                # Out-of-order keys and repeated word indices verify inverted-index reconstruction
                "abstract_inverted_index": {
                    "lattices": [4, 9],
                    "We": [0],
                    "model": [1],
                    "perovskite": [2],
                    "crystal": [3],
                    "via": [5],
                    "periodic": [6],
                    "diffusion": [7],
                    "over": [8],
                },
                "primary_location": {
                    "is_oa": False,
                    "landing_page_url": "https://www.nature.com/articles/s41563-026-01999-2",
                    "pdf_url": None,
                    "source": {"display_name": "Nature Materials"},
                },
                "open_access": {
                    "is_oa": True,
                    "oa_status": "green",
                    "oa_url": "https://dspace.mit.edu/handle/1721.1/19992",
                },
                "best_oa_location": {
                    "is_oa": True,
                    "landing_page_url": "https://dspace.mit.edu/handle/1721.1/19992",
                    "pdf_url": "https://dspace.mit.edu/bitstream/1721.1/19992/perovskite.pdf",
                    "source": {"display_name": "MIT DSpace"},
                },
            },
            {
                "id": "https://openalex.org/W4390000002",
                "doi": "https://doi.org/10.1126/sciadv.adq4455",
                "title": "Symmetry-Aware Flow Matching for Zeolite Frameworks",
                "publication_date": "2026-12-08",
                "authorships": [{"author": {"display_name": "Richard Barrer"}}],
                "abstract_inverted_index": {
                    "Generates": [0],
                    "porous": [1],
                    "zeolites": [2],
                    "with": [3],
                    "equivariant": [4],
                    "flow": [5],
                    "matching.": [6],
                },
                "primary_location": {
                    "is_oa": False,
                    "landing_page_url": "https://www.science.org/doi/10.1126/sciadv.adq4455",
                    "source": {"display_name": "Science Advances"},
                },
                "open_access": {
                    "is_oa": True,
                    "oa_status": "gold",
                    "oa_url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC9988776/",
                },
                "best_oa_location": None,
            },
            {
                "id": "https://openalex.org/W4390000003",
                "doi": "https://doi.org/10.1021/jacs.6c09999",
                "title": "Overflow OpenAlex Candidate Beyond Per-Source Cap",
                "publication_date": "2026-12-08",
                "authorships": [{"author": {"display_name": "Gilbert Lewis"}}],
                "abstract_inverted_index": {
                    "Crystal": [0],
                    "diffusion": [1],
                    "beyond": [2],
                    "cap.": [3],
                },
                "primary_location": {
                    "is_oa": False,
                    "landing_page_url": "https://pubs.acs.org/doi/10.1021/jacs.6c09999",
                    "source": {"display_name": "JACS"},
                },
                "open_access": {"is_oa": False, "oa_url": None},
            },
        ],
    }

    epmc_payload = {
        "hitCount": 4,
        "resultList": {
            "result": [
                {
                    "id": "PPR900101",
                    "source": "PPR",
                    "doi": "10.1101/2026.12.08.610001",
                    "title": "All-Atom Flow Matching for Antibody CDR Loops",
                    "firstPublicationDate": "2026-12-08",
                    "authorList": {
                        "author": [
                            {"firstName": "Cesar", "lastName": "Milstein", "fullName": "Milstein C"},
                            {"firstName": "Georges", "lastName": "Kohler", "fullName": "Kohler G"},
                        ]
                    },
                    "bookOrReportDetails": {"publisher": "bioRxiv"},
                    "abstractText": "Designs antibody CDR loops via torsional flow matching.",
                    "isOpenAccess": "Y",
                },
                {
                    "id": "PPR900102",
                    "source": "PPR",
                    "doi": "10.1101/2026.12.08.610002",
                    "title": "Excluded medRxiv Flow Matching Study for Ad Targeting",
                    "firstPublicationDate": "2026-12-08",
                    "authorList": {"author": [{"fullName": "Spammer X"}]},
                    "bookOrReportDetails": {"publisher": "medRxiv"},
                    "abstractText": "Applies flow matching to healthcare advertising auctions.",
                },
                {
                    "id": "39800111",
                    "source": "MED",
                    "pmid": "39800111",
                    "pmcid": "PMC11555000",
                    "doi": "10.1093/nar/gkae999",
                    "title": "Co-Transcriptional RNA Folding via Flow Matching",
                    "firstPublicationDate": "2026-12-09",
                    "authorList": {
                        "author": [
                            {"firstName": " Jennifer ", "lastName": "Doudna", "fullName": "Doudna J"}
                        ]
                    },
                    "journalTitle": "Nucleic Acids Research",
                    "abstractText": "<p>Models <i>de novo</i> RNA tertiary ensembles with flow matching.</p>",
                    "isOpenAccess": "Y",
                    "inEPMC": "Y",
                },
                {
                    "id": "39800222",
                    "source": "MED",
                    "pmid": "39800222",
                    "doi": "10.1016/j.cell.2026.12.001",
                    "title": "Overflow Europe PMC Candidate Beyond Per-Source Cap",
                    "firstPublicationDate": "2026-12-07",
                    "authorList": {"author": [{"firstName": "Francis", "lastName": "Crick"}]},
                    "journalTitle": "Cell",
                    "abstractText": "Overflow crystal diffusion entry.",
                },
            ]
        },
    }

    arxiv_xml = build_arxiv_atom_feed(
        [
            arxiv_entry(
                arxiv_id_with_version="2612.09001v1",
                title="Equivariant Crystal Diffusion for Superconductors",
                authors=["John Bardeen"],
                published="2026-12-09T09:00:00Z",
                summary="Predicts phonon-mediated superconductors via crystal diffusion.",
            )
        ]
    )

    nature_chem_rss = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"
     xmlns:dc="http://purl.org/dc/elements/1.1/"
     xmlns:prism="http://prismstandard.org/namespaces/basic/2.0/">
  <channel>
    <title>Nature Chemistry</title>
    <link>https://www.nature.com/nchem</link>
    <item>
      <title>Total Synthesis of Marine Alkaloids</title>
      <link>https://www.nature.com/articles/s41557-026-00100-1</link>
      <description>Classic palladium cross-coupling cascade with no generative keywords.</description>
      <dc:creator>Robert Woodward</dc:creator>
      <pubDate>Wed, 09 Dec 2026 10:00:00 GMT</pubDate>
      <prism:doi>10.1038/s41557-026-00100-1</prism:doi>
    </item>
    <item>
      <title>Flow Matching for Digital Advertising Creatives</title>
      <link>https://www.nature.com/articles/s41557-026-00101-2</link>
      <description>Excluded item matching flow matching and advertising.</description>
      <dc:creator>Ad Bot</dc:creator>
      <pubDate>Wed, 09 Dec 2026 09:00:00 GMT</pubDate>
    </item>
    <item>
      <title>Stale November Crystal Diffusion Study</title>
      <link>https://www.nature.com/articles/s41557-026-00050-0</link>
      <description>Out-of-window crystal diffusion paper from eight days earlier.</description>
      <dc:creator>Svante Arrhenius</dc:creator>
      <pubDate>Tue, 01 Dec 2026 10:00:00 GMT</pubDate>
    </item>
    <item>
      <title>Transition-State Flow Matching in Organocatalysis</title>
      <link>https://www.nature.com/articles/s41557-026-00201-5</link>
      <description>Samples minimum-energy reaction pathways via Riemannian flow matching.</description>
      <dc:creator>Benjamin List</dc:creator>
      <dc:creator>David MacMillan</dc:creator>
      <pubDate>Tue, 08 Dec 2026 17:00:00 GMT</pubDate>
      <prism:doi>10.1038/s41557-026-00201-5</prism:doi>
    </item>
    <item>
      <title>Ligand-Field Crystal Diffusion for Spin-Crossover Complexes</title>
      <link>https://www.nature.com/articles/s41557-026-00202-6</link>
      <description>Models spin-state switching barriers using crystal diffusion priors.</description>
      <dc:creator>Alfred Werner</dc:creator>
      <pubDate>Tue, 08 Dec 2026 15:00:00 GMT</pubDate>
      <prism:doi>10.1038/s41557-026-00202-6</prism:doi>
    </item>
    <item>
      <title>Overflow Nature Chemistry RSS Item Beyond Per-Source Cap</title>
      <link>https://www.nature.com/articles/s41557-026-00203-7</link>
      <description>Third matching crystal diffusion item in Nature Chemistry RSS.</description>
      <dc:creator>amadeo avogadro</dc:creator>
      <pubDate>Tue, 08 Dec 2026 11:00:00 GMT</pubDate>
    </item>
  </channel>
</rss>
"""

    prl_atom = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <title>PRL Recent Articles</title>
  <updated>2026-12-09T12:00:00Z</updated>
  <entry>
    <id>https://journals.aps.org/prl/abstract/10.1103/PhysRevLett.137.240001</id>
    <title>Phonon Anharmonicity via Score and Crystal Diffusion</title>
    <link rel="alternate" href="https://journals.aps.org/prl/abstract/10.1103/PhysRevLett.137.240001"/>
    <published>2026-12-09T08:30:00Z</published>
    <author><name>Eugene Wigner</name></author>
    <summary>Captures strongly anharmonic lattice dynamics with crystal diffusion.</summary>
  </entry>
  <entry>
    <id>https://journals.aps.org/prl/abstract/10.1103/PhysRevLett.137.240002</id>
    <title>Neutrino Oscillation Baseline Calibration</title>
    <link rel="alternate" href="https://journals.aps.org/prl/abstract/10.1103/PhysRevLett.137.240002"/>
    <published>2026-12-09T08:00:00Z</published>
    <author><name>Bruno Pontecorvo</name></author>
    <summary>Unrelated high-energy neutrino measurement.</summary>
  </entry>
</feed>
"""

    def handle_http(request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.openalex.org":
            openalex_requests.append(request)
            return httpx.Response(200, json=openalex_payload)
        if request.url.host == "www.ebi.ac.uk":
            epmc_requests.append(request)
            return httpx.Response(200, json=epmc_payload)
        if request.url.host == "export.arxiv.org":
            arxiv_requests.append(request)
            return httpx.Response(200, text=arxiv_xml)
        if str(request.url) == "https://www.nature.com/nchem.rss":
            rss_requests.append(request)
            return httpx.Response(200, text=nature_chem_rss)
        if str(request.url) == "https://journals.aps.org/rss/recent/prl.xml":
            rss_requests.append(request)
            return httpx.Response(200, text=prl_atom)
        return httpx.Response(404)

    stub_model = _StubCurationModel()
    exit_code = _run_harness_cli(
        tmp_path,
        transport=httpx.MockTransport(handle_http),
        stub_model=stub_model,
    )
    assert exit_code == 0

    # 1. OpenAlex query verification: polite-pool mailto, OR-joined keywords, publication window
    assert len(openalex_requests) == 1
    oa_params = openalex_requests[0].url.params
    assert oa_params["mailto"] == "curator@university.edu"
    assert '"flow matching" OR "crystal diffusion"' in oa_params["search"]
    assert "from_publication_date:2026-12-07" in oa_params["filter"]
    assert "to_publication_date:2026-12-09" in oa_params["filter"]

    # 2. Europe PMC query verification: core resultType, OR-joined keywords, FIRST_PDATE window
    assert len(epmc_requests) == 1
    epmc_params = epmc_requests[0].url.params
    assert epmc_params["resultType"] == "core"
    assert epmc_params["format"] == "json"
    assert '"flow matching" OR "crystal diffusion"' in epmc_params["query"]
    assert "FIRST_PDATE:[2026-12-07 TO 2026-12-09]" in epmc_params["query"]

    # 3. arXiv and both RSS/Atom Sources queried
    assert len(arxiv_requests) == 1
    assert len(rss_requests) == 2

    # 4. Persisted Digest & rendered HTML verify reconstructed OpenAlex abstract, Unpaywall OA links,
    # Europe PMC PubMed + bioRxiv, arXiv, and RSS/Atom local keyword/exclusion/cap enforcement.
    store = SqliteDigestStore(tmp_path / "data" / "digests.sqlite3")
    digest = store.load_digest(FIXED_NOW.date())
    digested_by_title = {entry.paper.title: entry.paper for entry in digest.papers}

    expected_titles = {
        "Riemannian Crystal Diffusion for Perovskite Lattices",
        "Symmetry-Aware Flow Matching for Zeolite Frameworks",
        "All-Atom Flow Matching for Antibody CDR Loops",
        "Co-Transcriptional RNA Folding via Flow Matching",
        "Equivariant Crystal Diffusion for Superconductors",
        "Transition-State Flow Matching in Organocatalysis",
        "Ligand-Field Crystal Diffusion for Spin-Crossover Complexes",
        "Phonon Anharmonicity via Score and Crystal Diffusion",
    }
    assert set(digested_by_title) == expected_titles

    perovskite = digested_by_title["Riemannian Crystal Diffusion for Perovskite Lattices"]
    assert (
        perovskite.abstract
        == "We model perovskite crystal lattices via periodic diffusion over lattices"
    )
    assert perovskite.canonical_url == "https://www.nature.com/articles/s41563-026-01999-2"
    assert (
        perovskite.open_access_url
        == "https://dspace.mit.edu/bitstream/1721.1/19992/perovskite.pdf"
    )

    zeolite = digested_by_title["Symmetry-Aware Flow Matching for Zeolite Frameworks"]
    assert zeolite.open_access_url == "https://pmc.ncbi.nlm.nih.gov/articles/PMC9988776/"

    rna_paper = digested_by_title["Co-Transcriptional RNA Folding via Flow Matching"]
    assert rna_paper.abstract == "Models de novo RNA tertiary ensembles with flow matching."
    assert rna_paper.authors == ["Jennifer Doudna"]

    rendered_html = (tmp_path / "output" / "index.html").read_text(encoding="utf-8")
    for title in expected_titles:
        assert title in rendered_html
    assert (
        "We model perovskite crystal lattices via periodic diffusion over lattices"
        in rendered_html
    )
    assert 'href="https://dspace.mit.edu/bitstream/1721.1/19992/perovskite.pdf"' in rendered_html
    assert 'href="https://pmc.ncbi.nlm.nih.gov/articles/PMC9988776/"' in rendered_html
    assert "Nature Materials (OpenAlex)" in rendered_html
    assert "bioRxiv (Europe PMC)" in rendered_html
    assert "Nucleic Acids Research (Europe PMC)" in rendered_html
    assert "Nature Chemistry (RSS)" in rendered_html
    assert "Physical Review Letters (RSS)" in rendered_html

    for excluded_or_capped in (
        "Excluded Flow Matching for Cryptocurrency Markets",
        "Overflow OpenAlex Candidate Beyond Per-Source Cap",
        "Excluded medRxiv Flow Matching Study for Ad Targeting",
        "Overflow Europe PMC Candidate Beyond Per-Source Cap",
        "Total Synthesis of Marine Alkaloids",
        "Flow Matching for Digital Advertising Creatives",
        "Stale November Crystal Diffusion Study",
        "Overflow Nature Chemistry RSS Item Beyond Per-Source Cap",
        "Neutrino Oscillation Baseline Calibration",
    ):
        assert excluded_or_capped not in rendered_html

    # 5. When mailto is not configured, OpenAlex requests omit the mailto parameter
    ws_no_mailto = tmp_path / "no_mailto"
    write_workspace_configs(ws_no_mailto, topics=topics)
    openalex_requests.clear()
    assert (
        _run_harness_cli(
            ws_no_mailto,
            transport=httpx.MockTransport(handle_http),
            stub_model=_StubCurationModel(),
        )
        == 0
    )
    assert "mailto" not in openalex_requests[0].url.params


def test_subsequent_runs_catch_up_from_last_digest_timestamp_bounded_by_max_lookback_days(
    tmp_path: Path,
) -> None:
    topics = [
        {
            "name": "Autonomous Lab Synthesis",
            "intent": "Self-driving laboratories and active-learning synthesis loops.",
            "keywords": ["self-driving laboratory"],
        }
    ]
    # Deliberately omit max_lookback_days from settings to verify its default of 7 days
    write_workspace_configs(
        tmp_path,
        settings={"initial_lookback_days": 2},
        topics=topics,
    )

    arxiv_queries: list[str] = []
    openalex_filters: list[str] = []
    epmc_queries: list[str] = []

    all_arxiv_entries = [
        arxiv_entry(
            arxiv_id_with_version="2612.20001v1",
            title="Day-One Baseline Self-Driving Laboratory",
            authors=["Ada Lovelace"],
            published="2026-11-30T18:00:00Z",
            summary="Establishes closed-loop robotic titration in a self-driving laboratory.",
        ),
        arxiv_entry(
            arxiv_id_with_version="2612.20002v1",
            title="Three-Day-Old Sleep-Gap Self-Driving Laboratory",
            authors=["Grace Hopper"],
            published="2026-12-02T10:00:00Z",
            summary="Published while the laptop slept for nearly four days.",
        ),
        arxiv_entry(
            arxiv_id_with_version="2612.20003v1",
            title="Nine-Day-Old Vacation Paper Beyond Seven-Day Cap",
            authors=["Margaret Hamilton"],
            published="2026-12-07T12:00:00Z",
            summary="Published nine days before Dec 16 wake-up, beyond default max_lookback_days=7.",
        ),
        arxiv_entry(
            arxiv_id_with_version="2612.20004v1",
            title="Five-Day-Old Vacation Paper Within Seven-Day Cap",
            authors=["Barbara Liskov"],
            published="2026-12-11T12:00:00Z",
            summary="Published five days before Dec 16 wake-up, within default max_lookback_days=7.",
        ),
    ]

    openalex_works = [
        {
            "id": "https://openalex.org/W4399100001",
            "doi": "https://doi.org/10.1038/s41586-026-77001-1",
            "title": "Weekend OpenAlex Self-Driving Laboratory Study",
            "publication_date": "2026-12-03",
            "authorships": [{"author": {"display_name": "Katherine Johnson"}}],
            "abstract_inverted_index": {
                "Bayesian": [0],
                "self-driving": [1],
                "laboratory": [2],
                "optimization.": [3],
            },
            "primary_location": {
                "is_oa": False,
                "landing_page_url": "https://www.nature.com/articles/s41586-026-77001-1",
                "source": {"display_name": "Nature"},
            },
            "open_access": {"is_oa": False, "oa_url": None},
        }
    ]

    def handle_http(request: httpx.Request) -> httpx.Response:
        if request.url.host == "export.arxiv.org":
            arxiv_queries.append(request.url.params["search_query"])
            return httpx.Response(200, text=build_arxiv_atom_feed(all_arxiv_entries))
        if request.url.host == "api.openalex.org":
            openalex_filters.append(request.url.params["filter"])
            return httpx.Response(200, json={"results": openalex_works})
        if request.url.host == "www.ebi.ac.uk":
            epmc_queries.append(request.url.params["query"])
            return httpx.Response(200, json={"resultList": {"result": []}})
        return httpx.Response(404)

    transport = httpx.MockTransport(handle_http)
    stub_model = _StubCurationModel()
    store = SqliteDigestStore(tmp_path / "data" / "digests.sqlite3")

    # Run 1 (Fresh DB on Dec 1 14:00 UTC): uses initial_lookback_days=2 -> [Nov 29 14:00, Dec 1 14:00]
    t1 = datetime(2026, 12, 1, 14, 0, tzinfo=UTC)
    assert _run_harness_cli(tmp_path, transport=transport, stub_model=stub_model, now=t1) == 0
    assert "submittedDate:[202611291400 TO 202612011400]" in arxiv_queries[-1]
    assert "from_publication_date:2026-11-29,to_publication_date:2026-12-01" == openalex_filters[-1]
    assert [p.paper.title for p in store.load_digest(t1.date()).papers] == [
        "Day-One Baseline Self-Driving Laboratory"
    ]

    # Run 2 (Wake from ~3.8-day sleep on Dec 5 09:00 UTC): queries since t1 [Dec 1 14:00, Dec 5 09:00]
    t2 = datetime(2026, 12, 5, 9, 0, tzinfo=UTC)
    assert _run_harness_cli(tmp_path, transport=transport, stub_model=stub_model, now=t2) == 0
    assert "submittedDate:[202612011400 TO 202612050900]" in arxiv_queries[-1]
    assert "from_publication_date:2026-12-01,to_publication_date:2026-12-05" == openalex_filters[-1]
    assert "FIRST_PDATE:[2026-12-01 TO 2026-12-05]" in epmc_queries[-1]
    run2_titles = {p.paper.title for p in store.load_digest(t2.date()).papers}
    assert run2_titles == {
        "Three-Day-Old Sleep-Gap Self-Driving Laboratory",
        "Weekend OpenAlex Self-Driving Laboratory Study",
    }

    # Run 3 (Wake from 11-day vacation on Dec 16 09:00 UTC): bounded by max_lookback_days=7 -> [Dec 9 09:00, Dec 16 09:00]
    t3 = datetime(2026, 12, 16, 9, 0, tzinfo=UTC)
    assert _run_harness_cli(tmp_path, transport=transport, stub_model=stub_model, now=t3) == 0
    assert "submittedDate:[202612090900 TO 202612160900]" in arxiv_queries[-1]
    assert "from_publication_date:2026-12-09,to_publication_date:2026-12-16" == openalex_filters[-1]
    run3_titles = {p.paper.title for p in store.load_digest(t3.date()).papers}
    assert run3_titles == {"Five-Day-Old Vacation Paper Within Seven-Day Cap"}

    # Run 4 (Explicit --days 10 override on Dec 16 10:00 UTC): overrides max_lookback_days to capture Dec 7 Paper
    t4 = datetime(2026, 12, 16, 10, 0, tzinfo=UTC)
    assert (
        _run_harness_cli(
            tmp_path,
            transport=transport,
            stub_model=stub_model,
            argv=("run", "--days", "10"),
            now=t4,
        )
        == 0
    )
    assert "submittedDate:[202612061000 TO 202612161000]" in arxiv_queries[-1]
    run4_titles = {p.paper.title for p in store.load_digest(t4.date()).papers}
    assert run4_titles == {
        "Five-Day-Old Vacation Paper Within Seven-Day Cap",
        "Nine-Day-Old Vacation Paper Beyond Seven-Day Cap",
    }


def test_same_run_deduplicates_papers_across_sources_by_doi_arxiv_id_and_title_author_fingerprint(
    tmp_path: Path,
) -> None:
    topics = [
        {
            "name": "Topic Alpha",
            "intent": "Active flow models for molecular catalysis.",
            "keywords": ["active flow"],
        },
        {
            "name": "Topic Beta",
            "intent": "Quantum wave-packet dynamics and equivariant simulation.",
            "keywords": ["wave packet"],
        },
    ]
    write_workspace_configs(
        tmp_path,
        settings={
            "rss_feeds": ["https://feeds.example.org/journal.rss"],
        },
        topics=topics,
    )

    # Work 1: Matches across OpenAlex (with Unpaywall OA URL) and Europe PMC via exact DOI
    # despite subtitle punctuation differences ("Catalyst Active Flow: Benchmarks" vs "Catalyst Active Flow - Reality")
    # Work 2: Matches across arXiv (2612.30002v1 under Topic Alpha), OpenAlex (10.48550/arXiv.2612.30002 under Topic Beta,
    # slightly updated v2 title), and RSS (arxiv.org/abs/2612.30002v2) via version-stripped arXiv ID.
    # Work 3: Matches across Europe PMC bioRxiv preprint (10.1101/..., author "Schrödinger E") and RSS journal feed
    # (10.1103/..., author "Schrodinger, Erwin") via normalized title + primary-author fingerprint.
    arxiv_alpha_xml = build_arxiv_atom_feed(
        [
            arxiv_entry(
                arxiv_id_with_version="2612.30002v1",
                title="Active Flow Samplers for Lattice Gauge Fields",
                authors=["Emmy Noether", "Hermann Weyl"],
                published="2026-12-09T08:00:00Z",
                summary="Introduces active flow samplers for gauge-equivariant observables.",
            )
        ]
    )

    openalex_alpha = {
        "results": [
            {
                "id": "https://openalex.org/W4399200001",
                "doi": "https://doi.org/10.1038/S41586-026-30001-X",
                "title": "Catalyst Active Flow: High-Throughput Screening",
                "publication_date": "2026-12-09",
                "authorships": [{"author": {"display_name": "Irving Langmuir"}}],
                "abstract_inverted_index": {
                    "Active": [0],
                    "flow": [1],
                    "accelerates": [2],
                    "catalyst": [3],
                    "screening.": [4],
                },
                "primary_location": {
                    "is_oa": False,
                    "landing_page_url": "https://www.nature.com/articles/s41586-026-30001-x",
                    "source": {"display_name": "Nature"},
                },
                "open_access": {
                    "is_oa": True,
                    "oa_url": "https://zenodo.org/records/30001/files/catalyst.pdf",
                },
            }
        ]
    }
    openalex_beta = {
        "results": [
            {
                "id": "https://openalex.org/W4399200002",
                "doi": "https://doi.org/10.48550/arXiv.2612.30002",
                "title": "Active Flow Samplers for Lattice Gauge Fields (Expanded v2 Title)",
                "publication_date": "2026-12-09",
                "authorships": [{"author": {"display_name": "Emmy Noether"}}],
                "abstract_inverted_index": {
                    "Wave": [0],
                    "packet": [1],
                    "and": [2],
                    "active": [3],
                    "flow": [4],
                    "samplers.": [5],
                },
                "primary_location": {
                    "is_oa": True,
                    "landing_page_url": "https://arxiv.org/abs/2612.30002",
                    "source": {"display_name": "arXiv"},
                },
                "open_access": {"is_oa": True, "oa_url": "https://arxiv.org/pdf/2612.30002.pdf"},
            }
        ]
    }

    epmc_alpha = {
        "resultList": {
            "result": [
                {
                    "id": "39930001",
                    "source": "MED",
                    "pmid": "39930001",
                    "doi": "10.1038/s41586-026-30001-x",
                    "title": "Catalyst Active Flow [PubMed Indexed Title Variant]",
                    "firstPublicationDate": "2026-12-09",
                    "authorList": {"author": [{"fullName": "Langmuir I"}]},
                    "journalTitle": "Nature",
                    "abstractText": "Active flow accelerates catalyst screening in PubMed.",
                }
            ]
        }
    }
    epmc_beta = {
        "resultList": {
            "result": [
                {
                    "id": "PPR930003",
                    "source": "PPR",
                    "doi": "10.1101/2026.12.08.700003",
                    "title": "Equivariant Wave-Packet Dynamics in Photoexcited Chromophores",
                    "firstPublicationDate": "2026-12-08",
                    "authorList": {"author": [{"fullName": "Schrödinger E"}]},
                    "bookOrReportDetails": {"publisher": "bioRxiv"},
                    "abstractText": "Simulates non-adiabatic wave packet splitting in chromophores.",
                }
            ]
        }
    }

    rss_xml = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"
     xmlns:dc="http://purl.org/dc/elements/1.1/"
     xmlns:prism="http://prismstandard.org/namespaces/basic/2.0/">
  <channel>
    <title>Journal Feed</title>
    <link>https://feeds.example.org</link>
    <item>
      <title>Active Flow Samplers for Lattice Gauge Fields (RSS Mirror)</title>
      <link>http://arxiv.org/abs/2612.30002v2</link>
      <description>Active flow and wave packet mirror entry on RSS.</description>
      <dc:creator>Noether, Emmy</dc:creator>
      <pubDate>Wed, 09 Dec 2026 11:00:00 GMT</pubDate>
    </item>
    <item>
      <title>Equivariant wave packet dynamics in photoexcited chromophores.</title>
      <link>https://journals.aps.org/prx/abstract/10.1103/PhysRevX.16.041099</link>
      <description>Peer-reviewed wave packet dynamics in photoexcited chromophores.</description>
      <dc:creator>Schrodinger, Erwin</dc:creator>
      <pubDate>Wed, 09 Dec 2026 12:00:00 GMT</pubDate>
      <prism:doi>10.1103/PhysRevX.16.041099</prism:doi>
    </item>
  </channel>
</rss>
"""

    def handle_http(request: httpx.Request) -> httpx.Response:
        if request.url.host == "export.arxiv.org":
            is_alpha = "active flow" in request.url.params["search_query"]
            return httpx.Response(
                200,
                text=arxiv_alpha_xml if is_alpha else build_arxiv_atom_feed([]),
            )
        if request.url.host == "api.openalex.org":
            is_alpha = "active flow" in request.url.params["search"]
            return httpx.Response(200, json=openalex_alpha if is_alpha else openalex_beta)
        if request.url.host == "www.ebi.ac.uk":
            is_alpha = "active flow" in request.url.params["query"]
            return httpx.Response(200, json=epmc_alpha if is_alpha else epmc_beta)
        if str(request.url) == "https://feeds.example.org/journal.rss":
            return httpx.Response(200, text=rss_xml)
        return httpx.Response(404)

    stub_model = _StubCurationModel()
    assert (
        _run_harness_cli(
            tmp_path,
            transport=httpx.MockTransport(handle_http),
            stub_model=stub_model,
        )
        == 0
    )

    # Exactly 3 distinct Papers enter Triage and Summarizer (never 7 duplicate listings!)
    assert len(stub_model.triage_batches) == 1
    triaged_candidates = stub_model.triage_batches[0]
    assert len(triaged_candidates) == 3
    assert len(stub_model.summarized_titles) == 3

    # Multi-Topic cross-Source matches merge candidate_topics and preserve Unpaywall OA metadata
    noether_triage = next(c for c in triaged_candidates if c["paper_id"] == "2612.30002")
    assert set(noether_triage["candidate_topics"]) == {"Topic Alpha", "Topic Beta"}

    store = SqliteDigestStore(tmp_path / "data" / "digests.sqlite3")
    digest = store.load_digest(FIXED_NOW.date())
    assert len(digest.papers) == 3
    langmuir_paper = next(
        entry.paper for entry in digest.papers if "Irving Langmuir" in entry.paper.authors
    )
    assert langmuir_paper.open_access_url == "https://zenodo.org/records/30001/files/catalyst.pdf"


def test_cross_run_ledger_suppresses_journal_publications_of_previously_digested_preprints(
    tmp_path: Path,
) -> None:
    topics = [
        {
            "name": "Molecular Flow & Radiolysis",
            "intent": "Flow matching for protein scaffolds and radical diffusion in nanoconfinement.",
            "keywords": ["flow matching", "radical diffusion"],
        }
    ]
    write_workspace_configs(
        tmp_path,
        settings={"rss_feeds": ["https://www.nature.com/nature.rss"]},
        topics=topics,
    )

    state = {"phase": 1}

    run1_arxiv = build_arxiv_atom_feed(
        [
            arxiv_entry(
                arxiv_id_with_version="2612.40001v1",
                title="Equivariant Flow-Matching for De Novo Protein Scaffolds",
                authors=["Ada Augusta Lovelace", "Charles Babbage"],
                published="2026-12-08T18:00:00Z",
                summary="Preprint introducing SE(3) flow matching for de novo protein scaffolds.",
            ),
            arxiv_entry(
                arxiv_id_with_version="2612.40099v1",
                title="Heuristic Prompt Tuning for Flow Matching Toys",
                authors=["Eve Spammer"],
                published="2026-12-08T17:00:00Z",
                summary="Low-relevance toy note on flow matching.",
            ),
        ]
    )
    run1_epmc = {
        "resultList": {
            "result": [
                {
                    "id": "PPR940001",
                    "source": "PPR",
                    "doi": "10.1101/2026.12.08.800111",
                    "title": "Radiolytic Radical Diffusion in Aqueous Nanoconfinement",
                    "firstPublicationDate": "2026-12-08",
                    "authorList": {"author": [{"fullName": "Curie-Skłodowska M"}]},
                    "bookOrReportDetails": {"publisher": "bioRxiv"},
                    "abstractText": "Quantifies hydroxyl radical diffusion in nanopores.",
                }
            ]
        }
    }
    run1_openalex = {
        "results": [
            {
                "id": "https://openalex.org/W4399400001",
                "doi": "https://doi.org/10.1021/jacs.6c12345",
                "title": "Early View: Resonance Flow Matching in Covalent Frameworks",
                "publication_date": "2026-12-09",
                "authorships": [{"author": {"display_name": "Linus Pauling"}}],
                "abstract_inverted_index": {
                    "Early": [0],
                    "view": [1],
                    "flow": [2],
                    "matching": [3],
                    "in": [4],
                    "frameworks.": [5],
                },
                "primary_location": {
                    "is_oa": False,
                    "landing_page_url": "https://pubs.acs.org/doi/10.1021/jacs.6c12345",
                    "source": {"display_name": "JACS"},
                },
                "open_access": {"is_oa": False, "oa_url": None},
            }
        ]
    }
    run1_rss = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel><title>Nature</title></channel></rss>
"""

    # Phase 2 (5 days later):
    # - arXiv preprint 2612.40001v1 is now published in Nature (via OpenAlex & Nature RSS) with new DOI,
    #   no arXiv ID, punctuated/re-cased title, and inverted author "Lovelace, Ada".
    # - bioRxiv preprint 10.1101/2026.12.08.800111 is now published in Cell (via PubMed/Europe PMC) with new DOI
    #   and ASCII-folded full author "Marie Curie-Sklodowska".
    # - Early-view JACS paper reappears in PubMed with exact DOI 10.1021/JACS.6C12345 and retitled print title.
    # - Low-scoring arXiv 2612.40099v1 reappears as v3 with a completely retitled v3 title.
    # - One genuinely new Science paper by "Ada Lovelace" with a distinct title must still be discovered.
    run2_arxiv = build_arxiv_atom_feed(
        [
            arxiv_entry(
                arxiv_id_with_version="2612.40099v3",
                title="Completely Retitled v3 Flow Matching Benchmark",
                authors=["Eve Spammer"],
                published="2026-12-13T12:00:00Z",
                summary="Retitled revision of previously triaged-and-rejected arXiv preprint.",
            )
        ]
    )
    run2_openalex = {
        "results": [
            {
                "id": "https://openalex.org/W4399500001",
                "doi": "https://doi.org/10.1038/s41586-026-90001-z",
                "title": "Equivariant flow matching for de novo protein scaffolds.",
                "publication_date": "2026-12-13",
                "authorships": [
                    {"author": {"display_name": "Lovelace, Ada"}},
                    {"author": {"display_name": "Babbage, Charles"}},
                ],
                "abstract_inverted_index": {
                    "Peer-reviewed": [0],
                    "journal": [1],
                    "edition": [2],
                    "of": [3],
                    "flow": [4],
                    "matching": [5],
                    "scaffolds.": [6],
                },
                "primary_location": {
                    "is_oa": False,
                    "landing_page_url": "https://www.nature.com/articles/s41586-026-90001-z",
                    "source": {"display_name": "Nature"},
                },
                "open_access": {"is_oa": False, "oa_url": None},
            },
            {
                "id": "https://openalex.org/W4399500002",
                "doi": "https://doi.org/10.1126/science.adz5555",
                "title": "Conformal Uncertainty Calibration for Flow Matching Scaffolds",
                "publication_date": "2026-12-14",
                "authorships": [{"author": {"display_name": "Ada Lovelace"}}],
                "abstract_inverted_index": {
                    "Distribution-free": [0],
                    "conformal": [1],
                    "calibration": [2],
                    "for": [3],
                    "flow": [4],
                    "matching.": [5],
                },
                "primary_location": {
                    "is_oa": False,
                    "landing_page_url": "https://www.science.org/doi/10.1126/science.adz5555",
                    "source": {"display_name": "Science"},
                },
                "open_access": {"is_oa": False, "oa_url": None},
            },
        ]
    }
    run2_epmc = {
        "resultList": {
            "result": [
                {
                    "id": "39950001",
                    "source": "MED",
                    "pmid": "39950001",
                    "doi": "10.1016/j.cell.2026.12.088",
                    "title": "Radiolytic radical diffusion in aqueous nanoconfinement.",
                    "firstPublicationDate": "2026-12-13",
                    "authorList": {
                        "author": [{"firstName": "Marie", "lastName": "Curie-Sklodowska"}]
                    },
                    "journalTitle": "Cell",
                    "abstractText": "Published Cell article on radical diffusion in nanopores.",
                },
                {
                    "id": "39950002",
                    "source": "MED",
                    "pmid": "39950002",
                    "doi": "10.1021/JACS.6C12345",
                    "title": "Resonance Flow Matching in Covalent Organic Frameworks: Final Print Edition",
                    "firstPublicationDate": "2026-12-13",
                    "authorList": {"author": [{"firstName": "Linus", "lastName": "Pauling"}]},
                    "journalTitle": "JACS",
                    "abstractText": "Final print edition with updated title and identical DOI.",
                },
            ]
        }
    }
    run2_rss = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"
     xmlns:dc="http://purl.org/dc/elements/1.1/"
     xmlns:prism="http://prismstandard.org/namespaces/basic/2.0/">
  <channel>
    <title>Nature</title>
    <item>
      <title>Equivariant flow matching for de novo protein scaffolds</title>
      <link>https://www.nature.com/articles/s41586-026-90001-z</link>
      <description>Nature RSS release for flow matching protein scaffolds.</description>
      <dc:creator>Ada Lovelace</dc:creator>
      <pubDate>Sun, 13 Dec 2026 15:00:00 GMT</pubDate>
      <prism:doi>10.1038/s41586-026-90001-z</prism:doi>
    </item>
  </channel>
</rss>
"""

    def handle_http(request: httpx.Request) -> httpx.Response:
        in_phase1 = state["phase"] == 1
        if request.url.host == "export.arxiv.org":
            return httpx.Response(200, text=run1_arxiv if in_phase1 else run2_arxiv)
        if request.url.host == "api.openalex.org":
            return httpx.Response(200, json=run1_openalex if in_phase1 else run2_openalex)
        if request.url.host == "www.ebi.ac.uk":
            return httpx.Response(200, json=run1_epmc if in_phase1 else run2_epmc)
        if str(request.url) == "https://www.nature.com/nature.rss":
            return httpx.Response(200, text=run1_rss if in_phase1 else run2_rss)
        return httpx.Response(404)

    stub_model = _StubCurationModel(
        scores_by_title={"Heuristic Prompt Tuning for Flow Matching Toys": 3},
        default_score=9,
    )
    transport = httpx.MockTransport(handle_http)
    store = SqliteDigestStore(tmp_path / "data" / "digests.sqlite3")

    t1 = datetime(2026, 12, 9, 14, 0, tzinfo=UTC)
    assert _run_harness_cli(tmp_path, transport=transport, stub_model=stub_model, now=t1) == 0
    assert len(stub_model.triage_batches) == 1
    assert len(stub_model.triage_batches[0]) == 4
    assert len(store.load_digest(t1.date()).papers) == 3

    # Run 2 five days later: all 4 previously seen works (including preprint->journal transitions!)
    # are suppressed prior to Triage; only the genuinely new Science paper enters Triage & Summarizer.
    state["phase"] = 2
    t2 = datetime(2026, 12, 14, 14, 0, tzinfo=UTC)
    assert _run_harness_cli(tmp_path, transport=transport, stub_model=stub_model, now=t2) == 0

    assert len(stub_model.triage_batches) == 2
    assert [c["title"] for c in stub_model.triage_batches[1]] == [
        "Conformal Uncertainty Calibration for Flow Matching Scaffolds"
    ]
    run2_digest = store.load_digest(t2.date())
    assert [entry.paper.title for entry in run2_digest.papers] == [
        "Conformal Uncertainty Calibration for Flow Matching Scaffolds"
    ]
    rendered_day2 = (tmp_path / "output" / "index.html").read_text(encoding="utf-8")
    assert "Conformal Uncertainty Calibration for Flow Matching Scaffolds" in rendered_day2
    assert "Equivariant flow matching for de novo protein scaffolds" not in rendered_day2
    assert "Radiolytic radical diffusion in aqueous nanoconfinement" not in rendered_day2
    assert "Final Print Edition" not in rendered_day2
    assert "Completely Retitled v3 Flow Matching Benchmark" not in rendered_day2
