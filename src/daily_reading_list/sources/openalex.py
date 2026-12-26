"""OpenAlex Works Source with inverted-index abstract reconstruction and Unpaywall OA URLs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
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
    extract_arxiv_id,
    extract_pmcid,
    format_or_keyword_query,
    format_venue_source_label,
    infer_full_text_urls,
    is_english_paper,
    is_excluded_repository_or_artifact,
    normalize_doi,
    normalize_publication_type,
    resolve_candidate_paper_id,
)

OPENALEX_WORKS_URL = "https://api.openalex.org/works"
_MAX_PAGINATION_PAGES = 5
_MAX_PER_PAGE = 200


def reconstruct_openalex_abstract(
    inverted_index: Mapping[str, Sequence[int]] | None,
) -> str:
    """Reconstruct plain-text abstract from an OpenAlex word-to-positions inverted index."""
    if not inverted_index:
        return ""
    positioned_tokens: list[tuple[int, int, str]] = []
    for order_idx, (token, positions) in enumerate(inverted_index.items()):
        if not isinstance(token, str) or not token.strip() or not isinstance(positions, Sequence):
            continue
        cleaned_token = token.strip()
        for pos in positions:
            if isinstance(pos, int) and not isinstance(pos, bool) and pos >= 0:
                positioned_tokens.append((pos, order_idx, cleaned_token))
    if not positioned_tokens:
        return ""
    positioned_tokens.sort(key=lambda item: (item[0], item[1]))
    seen_positions: set[int] = set()
    ordered_words: list[str] = []
    for pos, _, word in positioned_tokens:
        if pos not in seen_positions:
            seen_positions.add(pos)
            ordered_words.append(word)
    return clean_scholarly_text(" ".join(ordered_words))


def _first_location_url(location: Any) -> str | None:
    if not isinstance(location, Mapping):
        return None
    for key in ("pdf_url", "landing_page_url"):
        val = location.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


def _extract_unpaywall_oa_url(work: Mapping[str, Any]) -> str | None:
    best_oa_url = _first_location_url(work.get("best_oa_location"))
    if best_oa_url:
        return best_oa_url

    open_access = work.get("open_access")
    if isinstance(open_access, Mapping) and open_access.get("is_oa"):
        oa_url = open_access.get("oa_url")
        if isinstance(oa_url, str) and oa_url.strip():
            return oa_url.strip()

    primary_loc = work.get("primary_location")
    if isinstance(primary_loc, Mapping) and primary_loc.get("is_oa"):
        primary_oa_url = _first_location_url(primary_loc)
        if primary_oa_url:
            return primary_oa_url

    locations = work.get("locations")
    if isinstance(locations, Sequence):
        for loc in locations:
            if isinstance(loc, Mapping) and loc.get("is_oa"):
                loc_oa_url = _first_location_url(loc)
                if loc_oa_url:
                    return loc_oa_url
    return None


class OpenAlexSource:
    """Queries OpenAlex Works across Topics with polite-pool identification and Unpaywall OA links."""

    def __init__(self, client: httpx.Client, *, mailto: str | None = None) -> None:
        self._client = client
        self._mailto = mailto

    @property
    def name(self) -> str:
        return "OpenAlex"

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
        per_page = compute_fetch_page_size(
            candidate_limit,
            has_exclusions=topic.has_exclusions,
            max_page_size=_MAX_PER_PAGE,
        )
        search_expr = format_or_keyword_query(topic.keywords)
        filter_expr = (
            f"from_publication_date:{start_date.isoformat()},"
            f"to_publication_date:{end_date.isoformat()},"
            "language:en,"
            "type:article|preprint"
        )

        collected: list[Paper] = []
        seen_work_ids: set[str] = set()
        seen_in_topic: set[str] = set()

        for page in range(1, _MAX_PAGINATION_PAGES + 1):
            params: dict[str, str | int] = {
                "search": search_expr,
                "filter": filter_expr,
                "sort": "publication_date:desc",
                "per-page": per_page,
                "page": page,
            }
            if self._mailto:
                params["mailto"] = self._mailto

            response = self._client.get(OPENALEX_WORKS_URL, params=params)
            response.raise_for_status()
            payload = response.json()
            results = payload.get("results")
            if not isinstance(results, list) or not results:
                break

            new_raw_count = 0
            for work in results:
                if not isinstance(work, Mapping):
                    continue
                raw_work_id = str(work.get("id") or "").strip()
                if raw_work_id and raw_work_id not in seen_work_ids:
                    seen_work_ids.add(raw_work_id)
                    new_raw_count += 1

                paper = self._parse_work(work=work, topic=topic, window=window)
                if paper is None or paper.paper_id in seen_in_topic:
                    continue
                seen_in_topic.add(paper.paper_id)
                collected.append(paper)
                if len(collected) >= candidate_limit:
                    return collected

            if len(results) < per_page or new_raw_count == 0:
                break

        return collected

    def _parse_work(
        self,
        *,
        work: Mapping[str, Any],
        topic: Topic,
        window: DateWindow,
    ) -> Paper | None:
        title = clean_scholarly_text(str(work.get("title") or work.get("display_name") or ""))
        inverted_index = work.get("abstract_inverted_index")
        abstract = reconstruct_openalex_abstract(
            inverted_index if isinstance(inverted_index, Mapping) else None
        )
        if not title or not abstract:
            return None

        pub_date_raw = str(work.get("publication_date") or "").strip()
        if not pub_date_raw:
            return None
        try:
            pub_date = date.fromisoformat(pub_date_raw[:10])
        except ValueError:
            return None
        if not window.contains_date(pub_date):
            return None

        if topic.excludes_text(f"{title}\n{abstract}"):
            return None

        ids_map = work.get("ids")
        ids_dict = ids_map if isinstance(ids_map, Mapping) else {}
        doi = normalize_doi(str(work.get("doi") or ids_dict.get("doi") or ""))

        primary_loc = work.get("primary_location")
        primary_dict = primary_loc if isinstance(primary_loc, Mapping) else {}
        landing_url = str(primary_dict.get("landing_page_url") or "").strip()
        open_access_url = _extract_unpaywall_oa_url(work)

        arxiv_id = extract_arxiv_id(
            str(ids_dict.get("arxiv") or ""),
            doi,
            landing_url,
            open_access_url,
        )

        raw_openalex_id = str(work.get("id") or "").strip()
        short_openalex_id = raw_openalex_id.rsplit("/", maxsplit=1)[-1]
        paper_id = resolve_candidate_paper_id(
            arxiv_id=arxiv_id,
            doi=doi,
            source_prefix="openalex",
            fallback_id=short_openalex_id,
        )
        if paper_id is None:
            return None

        canonical_url = (
            landing_url
            or (f"https://doi.org/{doi}" if doi else "")
            or (open_access_url or "")
            or raw_openalex_id
        )
        if not canonical_url:
            return None

        authors: list[str] = []
        authorships = work.get("authorships")
        if isinstance(authorships, Sequence):
            for entry in authorships:
                if not isinstance(entry, Mapping):
                    continue
                author_obj = entry.get("author")
                raw_name = (
                    author_obj.get("display_name")
                    if isinstance(author_obj, Mapping)
                    else None
                ) or entry.get("raw_author_name")
                if isinstance(raw_name, str) and raw_name.strip():
                    authors.append(collapse_whitespace(raw_name))

        source_obj = primary_dict.get("source")
        venue_name = (
            str(source_obj.get("display_name") or "")
            if isinstance(source_obj, Mapping)
            else ""
        )

        resolved_urls = infer_full_text_urls(
            arxiv_id=arxiv_id,
            pmcid=extract_pmcid(str(ids_dict.get("pmcid") or "")),
            canonical_url=canonical_url,
            open_access_url=open_access_url,
        )

        pub_type = normalize_publication_type(
            [
                str(work.get("type") or ""),
                str(work.get("type_crossref") or ""),
            ]
        )
        source_label = format_venue_source_label(venue_name, "OpenAlex")
        raw_language = work.get("language")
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
