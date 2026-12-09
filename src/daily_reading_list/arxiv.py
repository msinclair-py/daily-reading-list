"""Deterministic arXiv Atom Source discovery and identifier normalization."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from datetime import UTC, datetime

import httpx

from daily_reading_list.domain import DateWindow, Paper, Topic

ARXIV_API_URL = "https://export.arxiv.org/api/query"
ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}
_VERSION_SUFFIX_RE = re.compile(r"v\d+$", flags=re.IGNORECASE)
_MAX_PAGINATION_PAGES = 5


def normalize_arxiv_base_id(raw_id: str) -> str:
    """Normalize an arXiv URL or identifier into its versionless base arXiv ID."""
    cleaned = raw_id.strip().split("?", maxsplit=1)[0].split("#", maxsplit=1)[0]
    if "/abs/" in cleaned:
        cleaned = cleaned.split("/abs/", maxsplit=1)[1]
    elif "/pdf/" in cleaned:
        cleaned = cleaned.split("/pdf/", maxsplit=1)[1]
    elif cleaned.lower().startswith("arxiv:"):
        cleaned = cleaned.split(":", maxsplit=1)[1]
    cleaned = cleaned.removesuffix(".pdf").strip("/").lower()
    return _VERSION_SUFFIX_RE.sub("", cleaned)


def _collapse_whitespace(text: str) -> str:
    return " ".join(text.split())


def _format_keyword_clause(keyword: str) -> str:
    stripped = keyword.strip()
    if " " in stripped:
        return f'all:"{stripped}"'
    return f"all:{stripped}"


def _format_arxiv_timestamp(moment: datetime) -> str:
    return moment.astimezone(UTC).strftime("%Y%m%d%H%M")


def build_arxiv_search_query(topic: Topic, window: DateWindow) -> str:
    or_keywords = " OR ".join(_format_keyword_clause(kw) for kw in topic.keywords)
    start_str = _format_arxiv_timestamp(window.start)
    end_str = _format_arxiv_timestamp(window.end)
    return f"({or_keywords}) AND submittedDate:[{start_str} TO {end_str}]"


class ArxivSource:
    """Queries the arXiv Atom Source across Topics and merges discovered Papers."""

    def __init__(self, client: httpx.Client) -> None:
        self._client = client

    def discover_papers(
        self,
        *,
        topics: Sequence[Topic],
        window: DateWindow,
        candidate_limit: int,
    ) -> list[Paper]:
        discovered_by_id: dict[str, Paper] = {}
        for topic in topics:
            for paper in self.fetch_topic_candidates(
                topic=topic,
                window=window,
                candidate_limit=candidate_limit,
            ):
                existing = discovered_by_id.get(paper.paper_id)
                if existing is None:
                    discovered_by_id[paper.paper_id] = paper
                elif topic.name not in existing.candidate_topics:
                    existing.candidate_topics.append(topic.name)
        return list(discovered_by_id.values())

    def fetch_topic_candidates(
        self,
        *,
        topic: Topic,
        window: DateWindow,
        candidate_limit: int,
    ) -> list[Paper]:
        search_query = build_arxiv_search_query(topic, window)
        has_exclusions = any(kw.strip() for kw in topic.exclude_keywords)
        page_size = (
            max(candidate_limit * 2, candidate_limit + 10)
            if has_exclusions
            else candidate_limit
        )

        collected: list[Paper] = []
        seen_raw_ids: set[str] = set()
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
            raw_ids, page_papers = self._parse_atom_entries(
                xml_text=response.text,
                topic=topic,
                window=window,
            )
            new_raw_ids = [rid for rid in raw_ids if rid not in seen_raw_ids]
            seen_raw_ids.update(raw_ids)

            for paper in page_papers:
                if paper.paper_id not in seen_in_topic:
                    seen_in_topic.add(paper.paper_id)
                    collected.append(paper)
                    if len(collected) >= candidate_limit:
                        return collected

            if not has_exclusions or len(raw_ids) < page_size or not new_raw_ids:
                break
            start_offset += len(raw_ids)

        return collected

    def _parse_atom_entries(
        self,
        *,
        xml_text: str,
        topic: Topic,
        window: DateWindow,
    ) -> tuple[list[str], list[Paper]]:
        root = ET.fromstring(xml_text)
        entries = root.findall("atom:entry", ATOM_NS)
        lowered_exclusions = [kw.lower() for kw in topic.exclude_keywords if kw.strip()]
        start_utc = window.start.astimezone(UTC)
        end_utc = window.end.astimezone(UTC)
        raw_ids: list[str] = []
        papers: list[Paper] = []

        for entry in entries:
            raw_id = entry.findtext("atom:id", default="", namespaces=ATOM_NS)
            if not raw_id.strip():
                continue
            base_id = normalize_arxiv_base_id(raw_id)
            raw_ids.append(base_id)

            title = _collapse_whitespace(
                entry.findtext("atom:title", default="", namespaces=ATOM_NS)
            )
            abstract = _collapse_whitespace(
                entry.findtext("atom:summary", default="", namespaces=ATOM_NS)
            )
            if not title or not abstract:
                continue

            published_raw = entry.findtext("atom:published", default="", namespaces=ATOM_NS).strip()
            if not published_raw:
                continue
            published_dt = datetime.fromisoformat(
                published_raw.replace("Z", "+00:00")
            ).astimezone(UTC)
            if published_dt < start_utc or published_dt > end_utc:
                continue

            haystack = f"{title}\n{abstract}".lower()
            if any(excluded in haystack for excluded in lowered_exclusions):
                continue

            authors = [
                _collapse_whitespace(name_el.text)
                for name_el in entry.findall("atom:author/atom:name", ATOM_NS)
                if name_el.text and name_el.text.strip()
            ]

            papers.append(
                Paper(
                    paper_id=base_id,
                    title=title,
                    authors=authors,
                    published_date=published_dt.date(),
                    source="arXiv",
                    abstract=abstract,
                    canonical_url=f"https://arxiv.org/abs/{base_id}",
                    candidate_topics=[topic.name],
                )
            )

        return raw_ids, papers
