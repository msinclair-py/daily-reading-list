"""Shared text, identifier, and Topic aggregation utilities across scholarly Sources."""

from __future__ import annotations

import html
import re
import xml.etree.ElementTree as ET
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, TypeVar
from urllib.parse import urlparse

import httpx

from daily_reading_list.domain import DateWindow, Paper, Topic

_FeedT = TypeVar("_FeedT")

_VERSION_SUFFIX_RE = re.compile(r"v\d+$", flags=re.IGNORECASE)
_INLINE_MARKUP_RE = re.compile(r"</?[a-zA-Z][a-zA-Z0-9:_-]*(?:\s[^<>]*)?>")
_DOI_EXTRACT_RE = re.compile(r"(10\.\d{4,9}/[^\s\"'<>?#]+)", flags=re.IGNORECASE)
_PMCID_RE = re.compile(r"\b(PMC\d+)\b", flags=re.IGNORECASE)
_STRUCTURED_XML_SUFFIXES = (".xml", "/fulltextxml")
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


def normalize_publication_type(raw_types: str | Sequence[str] | None) -> str | None:
    """Normalize upstream article/publication type strings into a compact canonical label."""
    if raw_types is None:
        return None
    items = [raw_types] if isinstance(raw_types, str) else list(raw_types)
    lowered = [collapse_whitespace(str(item)).lower() for item in items if str(item).strip()]
    if not lowered:
        return None

    def _has_any(tokens: tuple[str, ...]) -> bool:
        return any(any(tok in entry for tok in tokens) for entry in lowered)

    if _has_any(("dataset", "software", "supplementary", "paratext")):
        if _has_any(("dataset",)):
            return "dataset"
        if _has_any(("software",)):
            return "software"
        return "supplementary_materials"
    if _has_any(("review", "systematic review", "meta-analysis")):
        return "review"
    if _has_any(("editorial", "erratum", "corrigendum", "retraction", "news")):
        return "editorial"
    if _has_any(("comment", "letter", "perspective", "viewpoint", "correspondence")):
        return "commentary"
    if _has_any(("preprint", "posted-content")):
        return "preprint"
    if _has_any(("article", "research", "proceedings", "conference", "journal")):
        return "research_article"
    return lowered[0].replace(" ", "_")


_EXCLUDED_PUBLICATION_TYPES = frozenset(
    {
        "dataset",
        "software",
        "supplementary_materials",
        "paratext",
        "review",
        "editorial",
        "commentary",
        "erratum",
        "retraction",
    }
)
_EXCLUDED_REPO_DOI_PREFIXES = (
    "10.5281/zenodo.",
    "10.6084/",
    "10.5061/dryad.",
    "10.17632/",
    "10.7910/dvn/",
    "10.26036/cnp",
)
_EXCLUDED_REPO_HOSTS = frozenset(
    {
        "zenodo.org",
        "figshare.com",
        "datadryad.org",
        "data.mendeley.com",
        "dataverse.harvard.edu",
    }
)
_EXCLUDED_REPO_VENUE_TOKENS = (
    "zenodo",
    "figshare",
    "dryad",
    "dataverse",
    "mendeley data",
    "china national genebank database",
)
_EXCLUDED_ARCHIVE_EXTENSIONS = (".zip", ".tar", ".tar.gz", ".tgz", ".7z", ".rar", ".csv", ".tsv")

_NON_LATIN_SCRIPT_RE = re.compile(
    r"[\u0400-\u04FF"  # Cyrillic
    r"\u0590-\u05FF"  # Hebrew
    r"\u0600-\u06FF"  # Arabic
    r"\u0900-\u097F"  # Devanagari
    r"\u0E00-\u0E7F"  # Thai
    r"\u3040-\u30FF"  # Hiragana & Katakana
    r"\u3400-\u4DBF"  # CJK Extension A
    r"\u4E00-\u9FFF"  # CJK Unified Ideographs
    r"\uAC00-\uD7AF"  # Hangul
    r"]"
)


def is_excluded_repository_or_artifact(
    *,
    doi: str | None,
    canonical_url: str,
    source: str,
    publication_type: str | None,
) -> bool:
    """Return True for data/code repository deposits (e.g., Zenodo/Figshare/Dryad) or archive artifacts."""
    if publication_type and publication_type.strip().lower() in _EXCLUDED_PUBLICATION_TYPES:
        return True
    norm_doi = (doi or "").strip().lower()
    if norm_doi and any(norm_doi.startswith(prefix) for prefix in _EXCLUDED_REPO_DOI_PREFIXES):
        return True
    parsed = urlparse(canonical_url.strip())
    host = (parsed.hostname or "").lower()
    if host in _EXCLUDED_REPO_HOSTS or any(host.endswith(f".{h}") for h in _EXCLUDED_REPO_HOSTS):
        return True
    path_lower = parsed.path.lower()
    if any(path_lower.endswith(ext) for ext in _EXCLUDED_ARCHIVE_EXTENSIONS):
        return True
    source_lower = source.lower()
    return any(token in source_lower for token in _EXCLUDED_REPO_VENUE_TOKENS)


def is_english_paper(
    *,
    title: str,
    abstract: str,
    authors: Sequence[str],
    language: str | None = None,
) -> bool:
    """Return True when language metadata and text/author scripts indicate an English scholarly Paper."""
    if language is not None:
        cleaned_lang = collapse_whitespace(str(language)).lower()
        if cleaned_lang and not cleaned_lang.startswith("en"):
            return False
    if _NON_LATIN_SCRIPT_RE.search(title) or _NON_LATIN_SCRIPT_RE.search(abstract):
        return False
    non_empty_authors = [a.strip() for a in authors if a and a.strip()]
    return not (non_empty_authors and all(_NON_LATIN_SCRIPT_RE.search(a) for a in non_empty_authors))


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


@dataclass(frozen=True)
class InferredFullTextUrls:
    """Resolved Tier-1 structured URL and Tier-2 open-access URL for a discovered Paper."""

    structured_url: str | None
    open_access_url: str | None


def arxiv_html_url(arxiv_id: str) -> str:
    return f"https://arxiv.org/html/{arxiv_id}"


def arxiv_pdf_url(arxiv_id: str) -> str:
    return f"https://arxiv.org/pdf/{arxiv_id}"


def europe_pmc_full_text_xml_url(identifier: str) -> str:
    return f"https://www.ebi.ac.uk/europepmc/webservices/rest/{identifier}/fullTextXML"


def is_structured_xml_url(url: str) -> bool:
    return url.lower().endswith(_STRUCTURED_XML_SUFFIXES)


def extract_pmcid(*candidates: str | None) -> str | None:
    for value in candidates:
        if not value:
            continue
        match = _PMCID_RE.search(value)
        if match is not None:
            return match.group(1).upper()
    return None


def infer_full_text_urls(
    *,
    arxiv_id: str | None = None,
    pmcid: str | None = None,
    canonical_url: str = "",
    open_access_url: str | None = None,
    structured_url: str | None = None,
) -> InferredFullTextUrls:
    resolved_pmcid = (pmcid or "").strip().upper() or extract_pmcid(
        open_access_url,
        canonical_url,
    )
    resolved_structured = structured_url
    if resolved_structured is None:
        if arxiv_id:
            resolved_structured = arxiv_html_url(arxiv_id)
        elif resolved_pmcid:
            resolved_structured = europe_pmc_full_text_xml_url(resolved_pmcid)
        elif open_access_url and (
            "/html/" in open_access_url.lower() or is_structured_xml_url(open_access_url)
        ):
            resolved_structured = open_access_url

    resolved_open_access = open_access_url
    if (
        (resolved_open_access is None or resolved_open_access == canonical_url)
        and arxiv_id
        and arxiv_pdf_url(arxiv_id) != canonical_url
    ):
        resolved_open_access = arxiv_pdf_url(arxiv_id)

    return InferredFullTextUrls(
        structured_url=resolved_structured,
        open_access_url=resolved_open_access,
    )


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


@dataclass
class SourceDiscoveryCache:
    """Per-run polymorphic Source discovery cache across Shared and Personal Digest passes."""

    unified_window: DateWindow
    _topic_queries: dict[
        tuple[str, frozenset[str], frozenset[str]],
        tuple[DateWindow, list[tuple[Paper, datetime | None]]],
    ] = field(default_factory=dict)
    _feeds: dict[str, Any] = field(default_factory=dict)

    def resolve_topic_query(
        self,
        *,
        source_name: str,
        topic: Topic,
        consumer_window: DateWindow,
        candidate_limit: int,
        fetcher: Callable[[DateWindow], Sequence[tuple[Paper, datetime | None]]],
    ) -> list[Paper]:
        inc = frozenset(kw.strip().lower() for kw in topic.keywords if kw.strip())
        exc = frozenset(kw.strip().lower() for kw in topic.exclude_keywords if kw.strip())
        query_key = (source_name, inc, exc)
        cached = self._topic_queries.get(query_key)
        if cached is None or cached[0].start > consumer_window.start:
            effective_window = DateWindow(
                start=min(self.unified_window.start, consumer_window.start),
                end=self.unified_window.end,
            )
            fetched = fetcher(effective_window)
            stripped = [
                (paper.model_copy(update={"candidate_topics": []}), pub_dt)
                for paper, pub_dt in fetched
            ]
            self._topic_queries[query_key] = (effective_window, stripped)
            raw_items = stripped
        else:
            raw_items = cached[1]

        matched: list[Paper] = []
        for base_paper, pub_dt in raw_items:
            in_window = (
                consumer_window.contains_datetime(pub_dt)
                if pub_dt is not None
                else consumer_window.contains_date(base_paper.published_date)
            )
            if not in_window:
                continue
            matched.append(base_paper.model_copy(update={"candidate_topics": [topic.name]}))
            if len(matched) >= candidate_limit:
                break
        return matched

    def resolve_feed(
        self,
        *,
        feed_key: str,
        fetcher: Callable[[], _FeedT],
    ) -> _FeedT:
        if feed_key not in self._feeds:
            try:
                self._feeds[feed_key] = fetcher()
            except (httpx.HTTPError, ET.ParseError, ValueError) as exc:
                self._feeds[feed_key] = exc
        cached = self._feeds[feed_key]
        if isinstance(cached, Exception):
            raise cached
        return cached


def discover_cached_topic_papers(
    *,
    source_name: str,
    topics: Sequence[Topic],
    window: DateWindow,
    candidate_limit: int,
    cache: SourceDiscoveryCache | None,
    fetch_with_timestamps: Callable[
        [Topic, DateWindow, int], Sequence[tuple[Paper, datetime | None]]
    ],
) -> list[Paper]:
    def _for_topic(topic: Topic) -> Iterable[Paper]:
        if cache is None:
            return (paper for paper, _ in fetch_with_timestamps(topic, window, candidate_limit))
        return cache.resolve_topic_query(
            source_name=source_name,
            topic=topic,
            consumer_window=window,
            candidate_limit=candidate_limit,
            fetcher=lambda eff_win: fetch_with_timestamps(topic, eff_win, candidate_limit),
        )

    return discover_across_topics(topics, _for_topic)
