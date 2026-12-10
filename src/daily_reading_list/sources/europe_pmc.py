"""Europe PMC Source covering PubMed, PMC, bioRxiv, and medRxiv releases."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import UTC, date
from typing import Any

import httpx

from daily_reading_list.domain import DateWindow, Paper, Topic
from daily_reading_list.sources._common import (
    clean_scholarly_text,
    collapse_whitespace,
    compute_fetch_page_size,
    discover_across_topics,
    extract_arxiv_id,
    format_or_keyword_query,
    format_venue_source_label,
    normalize_doi,
)

EUROPE_PMC_SEARCH_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
_MAX_PAGINATION_PAGES = 5
_MAX_PAGE_SIZE = 1000


def _extract_epmc_authors(record: Mapping[str, Any]) -> list[str]:
    author_list = record.get("authorList")
    if isinstance(author_list, Mapping):
        raw_authors = author_list.get("author")
        if isinstance(raw_authors, Sequence):
            parsed: list[str] = []
            for item in raw_authors:
                if not isinstance(item, Mapping):
                    continue
                first = collapse_whitespace(str(item.get("firstName") or ""))
                last = collapse_whitespace(str(item.get("lastName") or ""))
                full = collapse_whitespace(
                    str(item.get("fullName") or item.get("collectiveName") or "")
                )
                if first and last:
                    parsed.append(f"{first} {last}")
                elif full:
                    parsed.append(full)
                elif last:
                    parsed.append(last)
            if parsed:
                return parsed

    author_string = str(record.get("authorString") or "").strip().rstrip(".")
    if author_string:
        return [
            collapse_whitespace(part)
            for part in author_string.split(",")
            if part.strip()
        ]
    return []


def _extract_epmc_urls(
    record: Mapping[str, Any],
    *,
    doi: str | None,
) -> tuple[str | None, str | None]:
    src_code = str(record.get("source") or "MED").strip()
    rec_id = str(record.get("id") or "").strip()
    pmid = str(record.get("pmid") or "").strip()
    pmcid = str(record.get("pmcid") or "").strip()
    is_oa = str(record.get("isOpenAccess") or "").upper() == "Y"

    landing_url: str | None = None
    oa_url: str | None = None

    url_list_wrapper = record.get("fullTextUrlList")
    if isinstance(url_list_wrapper, Mapping):
        entries = url_list_wrapper.get("fullTextUrl")
        if isinstance(entries, Sequence):
            for item in entries:
                if not isinstance(item, Mapping):
                    continue
                url = str(item.get("url") or "").strip()
                if not url:
                    continue
                style = str(item.get("documentStyle") or "").lower()
                avail = str(item.get("availabilityCode") or "").upper()
                if landing_url is None and style != "pdf":
                    landing_url = url
                if avail in {"OA", "F"} or is_oa:
                    if style == "pdf" or oa_url is None:
                        oa_url = url

    if oa_url is None and is_oa and pmcid:
        oa_url = f"https://europepmc.org/articles/{pmcid}?pdf=render"

    canonical_url = landing_url
    if not canonical_url:
        if src_code == "PPR" and doi:
            canonical_url = f"https://doi.org/{doi}"
        elif pmid:
            canonical_url = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
        elif rec_id:
            canonical_url = f"https://europepmc.org/article/{src_code}/{rec_id}"
        elif doi:
            canonical_url = f"https://doi.org/{doi}"

    return canonical_url, oa_url


class EuropePmcSource:
    """Queries Europe PMC across PubMed, PMC, bioRxiv, and medRxiv."""

    def __init__(self, client: httpx.Client, *, mailto: str | None = None) -> None:
        self._client = client
        self._mailto = mailto

    def discover_papers(
        self,
        *,
        topics: Sequence[Topic],
        window: DateWindow,
        candidate_limit: int,
    ) -> list[Paper]:
        return discover_across_topics(
            topics,
            lambda topic: self._fetch_topic_candidates(
                topic=topic,
                window=window,
                candidate_limit=candidate_limit,
            ),
        )

    def _fetch_topic_candidates(
        self,
        *,
        topic: Topic,
        window: DateWindow,
        candidate_limit: int,
    ) -> list[Paper]:
        start_date = window.start.astimezone(UTC).date()
        end_date = window.end.astimezone(UTC).date()
        page_size = compute_fetch_page_size(
            candidate_limit,
            has_exclusions=topic.has_exclusions,
            max_page_size=_MAX_PAGE_SIZE,
        )
        keywords_clause = format_or_keyword_query(topic.keywords)
        query = (
            f"({keywords_clause}) AND "
            f"(FIRST_PDATE:[{start_date.isoformat()} TO {end_date.isoformat()}])"
        )

        collected: list[Paper] = []
        seen_in_topic: set[str] = set()
        cursor_mark = "*"

        for _ in range(_MAX_PAGINATION_PAGES):
            params: dict[str, str | int] = {
                "query": query,
                "resultType": "core",
                "format": "json",
                "pageSize": page_size,
                "cursorMark": cursor_mark,
                "sort": "P_PDATE_D desc",
            }
            if self._mailto:
                params["email"] = self._mailto

            response = self._client.get(EUROPE_PMC_SEARCH_URL, params=params)
            response.raise_for_status()
            payload = response.json()
            result_list = payload.get("resultList")
            results = result_list.get("result") if isinstance(result_list, Mapping) else None
            if not isinstance(results, list) or not results:
                break

            for record in results:
                if not isinstance(record, Mapping):
                    continue
                paper = self._parse_record(
                    record=record,
                    topic=topic,
                    start_date=start_date,
                    end_date=end_date,
                )
                if paper is None or paper.paper_id in seen_in_topic:
                    continue
                seen_in_topic.add(paper.paper_id)
                collected.append(paper)
                if len(collected) >= candidate_limit:
                    return collected

            next_cursor = str(payload.get("nextCursorMark") or "").strip()
            if len(results) < page_size or not next_cursor or next_cursor == cursor_mark:
                break
            cursor_mark = next_cursor

        return collected

    def _parse_record(
        self,
        *,
        record: Mapping[str, Any],
        topic: Topic,
        start_date: date,
        end_date: date,
    ) -> Paper | None:
        title = clean_scholarly_text(str(record.get("title") or "")).rstrip(".")
        abstract = clean_scholarly_text(str(record.get("abstractText") or ""))
        if not title or not abstract:
            return None

        journal_info = record.get("journalInfo")
        journal_info_dict = journal_info if isinstance(journal_info, Mapping) else {}
        pub_date_raw = str(
            record.get("firstPublicationDate")
            or record.get("electronicPublicationDate")
            or journal_info_dict.get("printPublicationDate")
            or ""
        ).strip()
        if not pub_date_raw:
            return None
        if len(pub_date_raw) == 7:
            pub_date_raw = f"{pub_date_raw}-01"
        try:
            pub_date = date.fromisoformat(pub_date_raw[:10])
        except ValueError:
            return None
        if pub_date < start_date or pub_date > end_date:
            return None

        if topic.excludes_text(f"{title}\n{abstract}"):
            return None

        doi = normalize_doi(str(record.get("doi") or ""))
        canonical_url, oa_url = _extract_epmc_urls(record, doi=doi)
        if not canonical_url:
            return None

        arxiv_id = extract_arxiv_id(doi, canonical_url, oa_url)
        src_code = str(record.get("source") or "MED").strip().lower()
        rec_id = str(record.get("id") or record.get("pmid") or "").strip().lower()
        if arxiv_id:
            paper_id = arxiv_id
        elif doi:
            paper_id = f"doi:{doi}"
        elif rec_id:
            paper_id = f"epmc:{src_code}:{rec_id}"
        else:
            return None

        journal_obj = journal_info_dict.get("journal")
        book_details = record.get("bookOrReportDetails")
        venue = str(
            record.get("journalTitle")
            or (journal_obj.get("title") if isinstance(journal_obj, Mapping) else "")
            or (book_details.get("publisher") if isinstance(book_details, Mapping) else "")
            or ("PubMed" if src_code == "med" else "")
        )

        return Paper(
            paper_id=paper_id,
            title=title,
            authors=_extract_epmc_authors(record),
            published_date=pub_date,
            source=format_venue_source_label(venue, "Europe PMC"),
            abstract=abstract,
            canonical_url=canonical_url,
            candidate_topics=[topic.name],
            doi=doi,
            arxiv_id=arxiv_id,
            open_access_url=oa_url,
        )
