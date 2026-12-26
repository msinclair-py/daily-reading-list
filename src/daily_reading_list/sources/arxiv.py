"""Deterministic arXiv Atom Source discovery and identifier normalization."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections.abc import Sequence
from datetime import UTC, datetime

import httpx

from daily_reading_list.domain import DateWindow, Paper, Topic
from daily_reading_list.sources._common import (
    SourceDiscoveryCache,
    collapse_whitespace,
    compute_fetch_page_size,
    discover_cached_topic_papers,
    format_or_keyword_query,
    infer_full_text_urls,
    is_english_paper,
    is_excluded_repository_or_artifact,
    normalize_arxiv_base_id,
    normalize_doi,
)

ARXIV_API_URL = "https://export.arxiv.org/api/query"
ATOM_NS = {
    "atom": "http://www.w3.org/2005/Atom",
    "arxiv": "http://arxiv.org/schemas/atom",
}
_MAX_PAGINATION_PAGES = 5


def _format_arxiv_timestamp(moment: datetime) -> str:
    return moment.astimezone(UTC).strftime("%Y%m%d%H%M")


def build_arxiv_search_query(topic: Topic, window: DateWindow) -> str:
    or_keywords = format_or_keyword_query(topic.keywords, field_prefix="all:")
    start_str = _format_arxiv_timestamp(window.start)
    end_str = _format_arxiv_timestamp(window.end)
    return f"({or_keywords}) AND submittedDate:[{start_str} TO {end_str}]"


class ArxivSource:
    """Queries the arXiv Atom Source across Topics and merges discovered Papers."""

    def __init__(self, client: httpx.Client) -> None:
        self._client = client

    @property
    def name(self) -> str:
        return "arXiv"

    def discover_papers(
        self,
        *,
        topics: Sequence[Topic],
        window: DateWindow,
        candidate_limit: int,
        cache: SourceDiscoveryCache | None = None,
    ) -> list[Paper]:
        return discover_cached_topic_papers(
            source_name=self.name,
            topics=topics,
            window=window,
            candidate_limit=candidate_limit,
            cache=cache,
            fetch_with_timestamps=lambda topic, eff_win, lim: (
                self.fetch_topic_candidates_with_timestamps(
                    topic=topic,
                    window=eff_win,
                    candidate_limit=lim,
                )
            ),
        )

    def fetch_topic_candidates_with_timestamps(
        self,
        *,
        topic: Topic,
        window: DateWindow,
        candidate_limit: int,
    ) -> list[tuple[Paper, datetime]]:
        search_query = build_arxiv_search_query(topic, window)
        page_size = compute_fetch_page_size(
            candidate_limit,
            has_exclusions=topic.has_exclusions,
        )

        collected: list[tuple[Paper, datetime]] = []
        seen_entry_ids: set[str] = set()
        seen_in_topic: set[str] = set()
        start_offset = 0

        for _ in range(_MAX_PAGINATION_PAGES):
            response = self._client.get(
                ARXIV_API_URL,
                params={
                    "search_query": search_query,
                    "start": start_offset,
                    "max_results": page_size,
                    "sortBy": "submittedDate",
                    "sortOrder": "descending",
                },
            )
            response.raise_for_status()
            entry_base_ids, page_papers = self._parse_atom_entries(
                xml_text=response.text,
                topic=topic,
                window=window,
            )
            new_entry_ids = [eid for eid in entry_base_ids if eid not in seen_entry_ids]
            seen_entry_ids.update(entry_base_ids)

            for paper, pub_dt in page_papers:
                if paper.paper_id not in seen_in_topic:
                    seen_in_topic.add(paper.paper_id)
                    collected.append((paper, pub_dt))
                    if len(collected) >= candidate_limit:
                        return collected

            if len(entry_base_ids) < page_size or not new_entry_ids:
                break
            start_offset += len(entry_base_ids)

        return collected

    def _parse_atom_entries(
        self,
        *,
        xml_text: str,
        topic: Topic,
        window: DateWindow,
    ) -> tuple[list[str], list[tuple[Paper, datetime]]]:
        root = ET.fromstring(xml_text)
        entries = root.findall("atom:entry", ATOM_NS)
        entry_base_ids: list[str] = []
        papers: list[tuple[Paper, datetime]] = []

        for entry in entries:
            raw_id = entry.findtext("atom:id", default="", namespaces=ATOM_NS)
            if not raw_id.strip():
                continue
            base_id = normalize_arxiv_base_id(raw_id)
            entry_base_ids.append(base_id)

            title = collapse_whitespace(
                entry.findtext("atom:title", default="", namespaces=ATOM_NS)
            )
            abstract = collapse_whitespace(
                entry.findtext("atom:summary", default="", namespaces=ATOM_NS)
            )
            if not title or not abstract:
                continue

            published_raw = entry.findtext("atom:published", default="", namespaces=ATOM_NS).strip()
            if not published_raw:
                continue
            published_dt = datetime.fromisoformat(published_raw).astimezone(UTC)
            if not window.contains_datetime(published_dt):
                continue

            if topic.excludes_text(f"{title}\n{abstract}"):
                continue

            authors = [
                collapse_whitespace(name_el.text)
                for name_el in entry.findall("atom:author/atom:name", ATOM_NS)
                if name_el.text and name_el.text.strip()
            ]
            doi = normalize_doi(entry.findtext("arxiv:doi", default="", namespaces=ATOM_NS))
            canonical_url = f"https://arxiv.org/abs/{base_id}"
            if is_excluded_repository_or_artifact(
                doi=doi,
                canonical_url=canonical_url,
                source="arXiv",
                publication_type="preprint",
            ) or not is_english_paper(title=title, abstract=abstract, authors=authors):
                continue

            full_text_urls = infer_full_text_urls(
                arxiv_id=base_id,
                canonical_url=canonical_url,
            )
            papers.append(
                (
                    Paper(
                        paper_id=base_id,
                        title=title,
                        authors=authors,
                        published_date=published_dt.date(),
                        source="arXiv",
                        abstract=abstract,
                        canonical_url=f"https://arxiv.org/abs/{base_id}",
                        candidate_topics=[topic.name],
                        doi=doi,
                        arxiv_id=base_id,
                        open_access_url=full_text_urls.open_access_url,
                        structured_url=full_text_urls.structured_url,
                        publication_type="preprint",
                    ),
                    published_dt,
                )
            )

        return entry_base_ids, papers


__all__ = ["ARXIV_API_URL", "ArxivSource", "build_arxiv_search_query", "normalize_arxiv_base_id"]
