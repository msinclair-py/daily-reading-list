"""Europe PMC Source covering PubMed, PMC, bioRxiv, and medRxiv releases."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any

import httpx

from daily_reading_list.domain import DateWindow, Paper, Topic
from daily_reading_list.sources._common import (
    SourceDiscoveryCache,
    clean_scholarly_text,
    collapse_whitespace,
    compute_fetch_page_size,
    discover_cached_topic_papers,
    europe_pmc_full_text_xml_url,
    extract_arxiv_id,
    format_or_keyword_query,
    format_venue_source_label,
    infer_full_text_urls,
    is_english_paper,
    is_excluded_repository_or_artifact,
    normalize_doi,
    normalize_publication_type,
    resolve_candidate_paper_id,
)

EUROPE_PMC_SEARCH_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
_MAX_PAGINATION_PAGES = 5
_MAX_PAGE_SIZE = 1000


def _extract_epmc_authors(result: Mapping[str, Any]) -> list[str]:
    author_list = result.get("authorList")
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

    author_string = str(result.get("authorString") or "").strip().rstrip(".")
    if author_string:
        return [
            collapse_whitespace(part)
            for part in author_string.split(",")
            if part.strip()
        ]
    return []


def _extract_canonical_url(
    result: Mapping[str, Any],
    *,
    doi: str | None,
) -> str | None:
    src_code = str(result.get("source") or "MED").strip()
    entry_id = str(result.get("id") or "").strip()
    pmid = str(result.get("pmid") or "").strip()

    url_list_wrapper = result.get("fullTextUrlList")
    if isinstance(url_list_wrapper, Mapping):
        entries = url_list_wrapper.get("fullTextUrl")
        if isinstance(entries, Sequence):
            for item in entries:
                if not isinstance(item, Mapping):
                    continue
                url = str(item.get("url") or "").strip()
                style = str(item.get("documentStyle") or "").lower()
                if url and style != "pdf":
                    return url

    if src_code == "PPR" and doi:
        return f"https://doi.org/{doi}"
    if pmid:
        return f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
    if entry_id:
        return f"https://europepmc.org/article/{src_code}/{entry_id}"
    if doi:
        return f"https://doi.org/{doi}"
    return None


@dataclass(frozen=True)
class _EpmcFullTextUrls:
    structured_url: str | None
    open_access_pdf_url: str | None


def _is_open_epmc_url_entry(item: Mapping[str, Any], *, is_open_access_paper: bool) -> bool:
    code = str(item.get("availabilityCode") or "").strip().upper()
    label = str(item.get("availability") or "").strip().lower()
    if code in {"OA", "F"} or label in {"open access", "free"}:
        return True
    if code == "S" or "subscription" in label:
        return False
    return is_open_access_paper


def _extract_epmc_full_text_urls(result: Mapping[str, Any]) -> _EpmcFullTextUrls:
    pmcid = str(result.get("pmcid") or "").strip().upper()
    in_epmc = str(result.get("inEPMC") or "").strip().upper() == "Y"
    is_oa = str(result.get("isOpenAccess") or "").strip().upper() == "Y"
    src_code = str(result.get("source") or "").strip().upper()
    raw_id = str(result.get("id") or "").strip()

    structured_url: str | None = None
    if pmcid and (in_epmc or is_oa):
        structured_url = europe_pmc_full_text_xml_url(pmcid)
    elif src_code == "PPR" and in_epmc and raw_id:
        structured_url = europe_pmc_full_text_xml_url(raw_id)

    open_access_pdf_url: str | None = None
    url_list_wrapper = result.get("fullTextUrlList")
    if isinstance(url_list_wrapper, Mapping):
        entries = url_list_wrapper.get("fullTextUrl")
        if isinstance(entries, Sequence):
            for item in entries:
                if not isinstance(item, Mapping):
                    continue
                if not _is_open_epmc_url_entry(item, is_open_access_paper=is_oa):
                    continue
                url = str(item.get("url") or "").strip()
                if not url:
                    continue
                style = str(item.get("documentStyle") or "").strip().lower()
                if style == "pdf" and open_access_pdf_url is None:
                    open_access_pdf_url = url
                elif style in {"xml", "jats"} and structured_url is None:
                    structured_url = url

    return _EpmcFullTextUrls(
        structured_url=structured_url,
        open_access_pdf_url=open_access_pdf_url,
    )


class EuropePmcSource:
    """Queries Europe PMC across PubMed, PMC, bioRxiv, and medRxiv."""

    def __init__(self, client: httpx.Client) -> None:
        self._client = client

    @property
    def name(self) -> str:
        return "Europe PMC"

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
            fetch_with_timestamps=lambda topic, eff_win, lim: [
                (paper, None)
                for paper in self.fetch_topic_candidates(
                    topic=topic,
                    window=eff_win,
                    candidate_limit=lim,
                )
            ],
        )

    def fetch_topic_candidates(
        self,
        *,
        topic: Topic,
        window: DateWindow,
        candidate_limit: int,
    ) -> list[Paper]:
        start_date, end_date = window.utc_date_bounds()
        page_size = compute_fetch_page_size(
            candidate_limit,
            has_exclusions=topic.has_exclusions,
            max_page_size=_MAX_PAGE_SIZE,
        )
        keywords_clause = format_or_keyword_query(topic.keywords)
        query = (
            f"({keywords_clause}) AND "
            f"(FIRST_PDATE:[{start_date.isoformat()} TO {end_date.isoformat()}]) AND "
            '(LANG:"eng") AND NOT '
            '(PUB_TYPE:"review" OR PUB_TYPE:"editorial" OR PUB_TYPE:"letter" OR PUB_TYPE:"comment")'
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

            response = self._client.get(EUROPE_PMC_SEARCH_URL, params=params)
            response.raise_for_status()
            payload = response.json()
            result_list = payload.get("resultList")
            results = result_list.get("result") if isinstance(result_list, Mapping) else None
            if not isinstance(results, list) or not results:
                break

            for result in results:
                if not isinstance(result, Mapping):
                    continue
                paper = self._parse_result(result=result, topic=topic, window=window)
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

    def _parse_result(
        self,
        *,
        result: Mapping[str, Any],
        topic: Topic,
        window: DateWindow,
    ) -> Paper | None:
        title = clean_scholarly_text(str(result.get("title") or "")).rstrip(".")
        abstract = clean_scholarly_text(str(result.get("abstractText") or ""))
        if not title or not abstract:
            return None

        journal_info = result.get("journalInfo")
        journal_info_dict = journal_info if isinstance(journal_info, Mapping) else {}
        pub_date_raw = str(
            result.get("firstPublicationDate")
            or result.get("electronicPublicationDate")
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
        if not window.contains_date(pub_date):
            return None

        if topic.excludes_text(f"{title}\n{abstract}"):
            return None

        doi = normalize_doi(str(result.get("doi") or ""))
        canonical_url = _extract_canonical_url(result, doi=doi)
        if not canonical_url:
            return None

        arxiv_id = extract_arxiv_id(doi, canonical_url)
        src_code = str(result.get("source") or "MED").strip().lower()
        entry_id = str(result.get("id") or result.get("pmid") or "").strip().lower()
        fallback_id = f"{src_code}:{entry_id}" if entry_id else ""
        paper_id = resolve_candidate_paper_id(
            arxiv_id=arxiv_id,
            doi=doi,
            source_prefix="epmc",
            fallback_id=fallback_id,
        )
        if paper_id is None:
            return None

        journal_obj = journal_info_dict.get("journal")
        book_details = result.get("bookOrReportDetails")
        venue = str(
            result.get("journalTitle")
            or (journal_obj.get("title") if isinstance(journal_obj, Mapping) else "")
            or (book_details.get("publisher") if isinstance(book_details, Mapping) else "")
            or ("PubMed" if src_code == "med" else "")
        )

        epmc_urls = _extract_epmc_full_text_urls(result)
        resolved_urls = infer_full_text_urls(
            arxiv_id=arxiv_id,
            canonical_url=canonical_url,
            open_access_url=epmc_urls.open_access_pdf_url,
            structured_url=epmc_urls.structured_url,
        )

        pub_type_list = result.get("pubTypeList")
        raw_pub_types: list[str] = []
        if isinstance(pub_type_list, Mapping):
            entries = pub_type_list.get("pubType")
            if isinstance(entries, Sequence) and not isinstance(entries, str):
                raw_pub_types.extend(str(item) for item in entries)
            elif isinstance(entries, str):
                raw_pub_types.append(entries)
        if src_code == "ppr":
            raw_pub_types.append("preprint")
        pub_type = normalize_publication_type(raw_pub_types)
        source_label = format_venue_source_label(venue, "Europe PMC")
        authors = _extract_epmc_authors(result)
        raw_language = result.get("language")
        if is_excluded_repository_or_artifact(
            doi=doi,
            canonical_url=canonical_url,
            source=source_label,
            publication_type=pub_type,
        ):
            return None
        if not is_english_paper(
            title=title,
            abstract=abstract,
            authors=authors,
            language=str(raw_language) if raw_language is not None else None,
        ):
            return None

        return Paper(
            paper_id=paper_id,
            title=title,
            authors=authors,
            published_date=pub_date,
            source=source_label,
            abstract=abstract,
            canonical_url=canonical_url,
            candidate_topics=[topic.name],
            doi=doi,
            arxiv_id=arxiv_id,
            open_access_url=resolved_urls.open_access_url,
            structured_url=resolved_urls.structured_url,
            publication_type=pub_type,
        )
