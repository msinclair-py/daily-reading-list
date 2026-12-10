"""Shared text, identifier, and Topic aggregation utilities across scholarly Sources."""

from __future__ import annotations

import html
import re
from collections.abc import Callable, Iterable, Sequence

from daily_reading_list.domain import Paper, Topic

_VERSION_SUFFIX_RE = re.compile(r"v\d+$", flags=re.IGNORECASE)
_INLINE_MARKUP_RE = re.compile(r"</?[a-zA-Z][a-zA-Z0-9:_-]*(?:\s[^<>]*)?>")
_DOI_EXTRACT_RE = re.compile(r"(10\.\d{4,9}/[^\s\"'<>?#]+)", flags=re.IGNORECASE)
_ARXIV_DATACITE_PREFIX = "10.48550/arxiv."
_RSS_EMAIL_WITH_NAME_RE = re.compile(r"^\s*[^@\s]+@[^@\s]+\s*\(([^()]+)\)\s*$")
_ARXIV_URL_OR_TAG_RE = re.compile(
    r"(?:arxiv\.org/(?:abs|pdf)/|arxiv:|10\.48550/arxiv\.)"
    r"([a-z\-]+(?:\.[a-z]{2})?/\d{7}|\d{4}\.\d{4,5})(?:v\d+)?",
    flags=re.IGNORECASE,
)


def normalize_arxiv_base_id(raw_id: str) -> str:
    """Normalize an arXiv URL, DataCite DOI, or identifier into its versionless base arXiv ID."""
    cleaned = raw_id.strip().split("?", maxsplit=1)[0].split("#", maxsplit=1)[0]
    lowered = cleaned.lower()
    if "/abs/" in lowered:
        idx = lowered.index("/abs/")
        cleaned = cleaned[idx + len("/abs/") :]
    elif "/pdf/" in lowered:
        idx = lowered.index("/pdf/")
        cleaned = cleaned[idx + len("/pdf/") :]
    elif _ARXIV_DATACITE_PREFIX in lowered:
        idx = lowered.index(_ARXIV_DATACITE_PREFIX)
        cleaned = cleaned[idx + len(_ARXIV_DATACITE_PREFIX) :]
    elif lowered.startswith("arxiv:"):
        cleaned = cleaned[len("arxiv:") :]
    cleaned = cleaned.lower().removesuffix(".pdf").strip("/")
    return _VERSION_SUFFIX_RE.sub("", cleaned)


def collapse_whitespace(text: str) -> str:
    return " ".join(text.split())


def clean_scholarly_text(raw: str) -> str:
    """Strip inline HTML/JATS tags without corrupting numeric inequalities like `< 10^6`."""
    without_tags = _INLINE_MARKUP_RE.sub(" ", raw)
    return collapse_whitespace(html.unescape(without_tags))


def clean_author_display_name(raw: str) -> str:
    """Normalize author display strings, extracting `(Full Name)` from RSS 2.0 `email (Full Name)`."""
    collapsed = collapse_whitespace(raw)
    email_match = _RSS_EMAIL_WITH_NAME_RE.match(collapsed)
    if email_match is not None:
        return collapse_whitespace(email_match.group(1))
    return collapsed


def format_or_keyword_query(keywords: Sequence[str], *, field_prefix: str = "") -> str:
    clauses: list[str] = []
    for kw in keywords:
        stripped = kw.strip()
        if not stripped:
            continue
        formatted = f'"{stripped}"' if " " in stripped else stripped
        clauses.append(f"{field_prefix}{formatted}")
    return " OR ".join(clauses)


def format_venue_source_label(venue: str | None, source_name: str) -> str:
    cleaned_venue = collapse_whitespace(venue or "")
    if cleaned_venue and cleaned_venue.lower() != source_name.lower():
        return f"{cleaned_venue} ({source_name})"
    return source_name


def compute_fetch_page_size(
    candidate_limit: int,
    *,
    has_exclusions: bool,
    max_page_size: int | None = None,
) -> int:
    desired = (
        max(candidate_limit * 2, candidate_limit + 10)
        if has_exclusions
        else candidate_limit
    )
    if max_page_size is not None:
        return min(max_page_size, desired)
    return desired


def normalize_doi(raw: str | None) -> str | None:
    if not raw:
        return None
    cleaned = html.unescape(raw).strip()
    for prefix in (
        "https://doi.org/",
        "http://doi.org/",
        "https://dx.doi.org/",
        "http://dx.doi.org/",
        "urn:doi:",
        "doi:",
    ):
        if cleaned.lower().startswith(prefix):
            cleaned = cleaned[len(prefix) :].strip()
            break
    match = _DOI_EXTRACT_RE.search(cleaned)
    if match is None:
        return None
    doi = match.group(1).rstrip(".,;)]}").lower()
    return doi or None


def extract_arxiv_id(*candidates: str | None) -> str | None:
    for value in candidates:
        if not value:
            continue
        match = _ARXIV_URL_OR_TAG_RE.search(value)
        if match is not None:
            return normalize_arxiv_base_id(match.group(1))
    return None


def resolve_candidate_paper_id(
    *,
    arxiv_id: str | None,
    doi: str | None,
    source_prefix: str,
    fallback_id: str,
) -> str | None:
    if arxiv_id:
        return arxiv_id
    if doi:
        return f"doi:{doi}"
    cleaned_fallback = fallback_id.strip().lower()
    if cleaned_fallback:
        return f"{source_prefix}:{cleaned_fallback}"
    return None


def discover_across_topics(
    topics: Sequence[Topic],
    fetch_for_topic: Callable[[Topic], Iterable[Paper]],
) -> list[Paper]:
    discovered_by_id: dict[str, Paper] = {}
    for topic in topics:
        for paper in fetch_for_topic(topic):
            existing = discovered_by_id.get(paper.paper_id)
            if existing is None:
                discovered_by_id[paper.paper_id] = paper
            else:
                discovered_by_id[paper.paper_id] = existing.with_additional_topic(topic.name)
    return list(discovered_by_id.values())
