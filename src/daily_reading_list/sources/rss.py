"""Generic RSS 2.0, RSS 1.0 (RDF), and Atom 1.0 Source with local Topic matching."""

from __future__ import annotations

import email.utils
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from urllib.parse import urlparse

import httpx

from daily_reading_list.config import RssFeedConfig
from daily_reading_list.domain import DateWindow, Paper, Topic
from daily_reading_list.sources._common import (
    SourceDiscoveryCache,
    clean_author_display_name,
    clean_scholarly_text,
    discover_across_topics,
    extract_arxiv_id,
    format_venue_source_label,
    infer_full_text_urls,
    is_english_paper,
    is_excluded_repository_or_artifact,
    normalize_doi,
    resolve_candidate_paper_id,
)

_ATOM_NS = "http://www.w3.org/2005/Atom"
_RDF_NS = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
_RSS1_NS = "http://purl.org/rss/1.0/"
_CONTENT_NS = "http://purl.org/rss/1.0/modules/content/"
_DC_NS = "http://purl.org/dc/elements/1.1/"
_PRISM_NS = "http://prismstandard.org/namespaces/basic/2.0/"


@dataclass(frozen=True)
class _ParsedFeedEntry:
    order_index: int
    published_dt: datetime | None
    base_paper: Paper

    def within_window(self, window: DateWindow) -> bool:
        if self.published_dt is not None:
            return window.contains_datetime(self.published_dt)
        return window.contains_date(self.base_paper.published_date)

    def sort_key(self) -> tuple[float, int]:
        if self.published_dt is not None:
            ts = self.published_dt.timestamp()
        else:
            pub_date = self.base_paper.published_date
            ts = datetime(pub_date.year, pub_date.month, pub_date.day, tzinfo=UTC).timestamp()
        return (-ts, self.order_index)

    def for_topic(self, topic_name: str) -> Paper:
        return self.base_paper.with_additional_topic(topic_name)


def _local_tag(tag: str) -> str:
    if "}" in tag:
        return tag.split("}", maxsplit=1)[1]
    return tag


def _find_first_text(elem: ET.Element, candidates: Sequence[str]) -> str:
    for tag_name in candidates:
        child = elem.find(tag_name)
        if child is not None:
            raw = "".join(child.itertext()).strip()
            if raw:
                return raw
    return ""


def _extract_cleaned_authors(elements: Iterable[ET.Element]) -> list[str]:
    authors: list[str] = []
    for elem in elements:
        if elem.text:
            cleaned = clean_author_display_name(elem.text)
            if cleaned:
                authors.append(cleaned)
    return authors


def _parse_feed_timestamp(raw: str) -> tuple[date, datetime | None] | None:
    cleaned = raw.strip()
    if not cleaned:
        return None

    if len(cleaned) == 10 and cleaned[4] == "-" and cleaned[7] == "-":
        try:
            return date.fromisoformat(cleaned), None
        except ValueError:
            pass

    iso_candidate = cleaned.replace("Z", "+00:00")
    try:
        parsed_dt = datetime.fromisoformat(iso_candidate)
        if parsed_dt.tzinfo is None:
            parsed_dt = parsed_dt.replace(tzinfo=UTC)
        else:
            parsed_dt = parsed_dt.astimezone(UTC)
        return parsed_dt.date(), parsed_dt
    except ValueError:
        pass

    try:
        rfc_dt = email.utils.parsedate_to_datetime(cleaned)
        if rfc_dt.tzinfo is None:
            rfc_dt = rfc_dt.replace(tzinfo=UTC)
        else:
            rfc_dt = rfc_dt.astimezone(UTC)
        return rfc_dt.date(), rfc_dt
    except (TypeError, ValueError):
        return None


def _build_feed_entry(
    *,
    idx: int,
    source_label: str,
    raw_title: str,
    raw_abstract: str,
    raw_date: str,
    canonical_url: str,
    fallback_id: str,
    authors: list[str],
    doi_candidates: Sequence[str],
    arxiv_candidates: Sequence[str | None],
    open_access_url: str | None = None,
) -> _ParsedFeedEntry | None:
    title = clean_scholarly_text(raw_title)
    abstract = clean_scholarly_text(raw_abstract)
    if not title or not abstract or not canonical_url:
        return None

    parsed_time = _parse_feed_timestamp(raw_date)
    if parsed_time is None:
        return None
    pub_date, pub_dt = parsed_time

    doi: str | None = None
    for candidate in doi_candidates:
        doi = normalize_doi(candidate)
        if doi is not None:
            break

    arxiv_id = extract_arxiv_id(*arxiv_candidates, doi)
    paper_id = resolve_candidate_paper_id(
        arxiv_id=arxiv_id,
        doi=doi,
        source_prefix="rss",
        fallback_id=fallback_id or canonical_url,
    )
    if paper_id is None:
        return None
    if is_excluded_repository_or_artifact(
        doi=doi,
        canonical_url=canonical_url,
        source=source_label,
        publication_type=None,
    ) or not is_english_paper(title=title, abstract=abstract, authors=authors):
        return None

    resolved_urls = infer_full_text_urls(
        arxiv_id=arxiv_id,
        canonical_url=canonical_url,
        open_access_url=open_access_url,
    )

    return _ParsedFeedEntry(
        order_index=idx,
        published_dt=pub_dt,
        base_paper=Paper(
            paper_id=paper_id,
            title=title,
            authors=authors,
            published_date=pub_date,
            source=source_label,
            abstract=abstract,
            canonical_url=canonical_url,
            candidate_topics=[],
            doi=doi,
            arxiv_id=arxiv_id,
            open_access_url=resolved_urls.open_access_url,
            structured_url=resolved_urls.structured_url,
        ),
    )


class RssSource:
    """Fetches a configured RSS or Atom feed once per run and matches Topic keywords locally."""

    def __init__(self, client: httpx.Client, *, feed: RssFeedConfig) -> None:
        self._client = client
        self._feed = feed

    @property
    def name(self) -> str:
        if self._feed.name:
            return f"{self._feed.name} (RSS)"
        host = urlparse(self._feed.url).hostname or self._feed.url
        return f"RSS ({host})"

    def fetch_parsed_entries(self) -> list[_ParsedFeedEntry]:
        response = self._client.get(self._feed.url)
        response.raise_for_status()
        return self._parse_feed(response.text)

    def discover_from_entries(
        self,
        *,
        entries: Sequence[_ParsedFeedEntry],
        topics: Sequence[Topic],
        window: DateWindow,
        candidate_limit: int,
    ) -> list[Paper]:
        windowed_entries = [entry for entry in entries if entry.within_window(window)]
        windowed_entries.sort(key=_ParsedFeedEntry.sort_key)

        return discover_across_topics(
            topics,
            lambda topic: self._match_topic_entries(
                entries=windowed_entries,
                topic=topic,
                candidate_limit=candidate_limit,
            ),
        )

    def discover_papers(
        self,
        *,
        topics: Sequence[Topic],
        window: DateWindow,
        candidate_limit: int,
        cache: SourceDiscoveryCache | None = None,
    ) -> list[Paper]:
        entries = (
            self.fetch_parsed_entries()
            if cache is None
            else cache.resolve_feed(feed_key=self._feed.url, fetcher=self.fetch_parsed_entries)
        )
        return self.discover_from_entries(
            entries=entries,
            topics=topics,
            window=window,
            candidate_limit=candidate_limit,
        )

    def _match_topic_entries(
        self,
        *,
        entries: Sequence[_ParsedFeedEntry],
        topic: Topic,
        candidate_limit: int,
    ) -> list[Paper]:
        matched: list[Paper] = []
        seen_in_topic: set[str] = set()
        for entry in entries:
            paper = entry.base_paper
            combined = f"{paper.title}\n{paper.abstract}"
            if not topic.matches_text(combined) or topic.excludes_text(combined):
                continue
            if paper.paper_id in seen_in_topic:
                continue
            seen_in_topic.add(paper.paper_id)
            matched.append(entry.for_topic(topic.name))
            if len(matched) >= candidate_limit:
                break
        return matched

    def _parse_feed(self, xml_text: str) -> list[_ParsedFeedEntry]:
        root = ET.fromstring(xml_text)
        root_local = _local_tag(root.tag).lower()

        if root_local == "feed":
            feed_title = _find_first_text(root, [f"{{{_ATOM_NS}}}title", "title"])
            raw_items = root.findall(f"{{{_ATOM_NS}}}entry") or root.findall("entry")
            is_atom = True
        elif root_local == "rdf":
            meta_el = root.find(f"{{{_RSS1_NS}}}channel") or root.find("channel")
            feed_title = (
                _find_first_text(meta_el, [f"{{{_RSS1_NS}}}title", "title"])
                if meta_el is not None
                else ""
            )
            raw_items = root.findall(f"{{{_RSS1_NS}}}item") or root.findall("item")
            is_atom = False
        else:
            meta_el = root.find("channel")
            feed_title = _find_first_text(meta_el, ["title"]) if meta_el is not None else ""
            raw_items = meta_el.findall("item") if meta_el is not None else root.findall(".//item")
            is_atom = False

        fallback_host = urlparse(self._feed.url).hostname or "RSS"
        venue_name = self._feed.name or clean_scholarly_text(feed_title) or fallback_host
        source_label = format_venue_source_label(venue_name, "RSS")

        parsed_entries: list[_ParsedFeedEntry] = []
        for idx, elem in enumerate(raw_items):
            parsed = (
                self._parse_atom_entry(elem, idx=idx, source_label=source_label)
                if is_atom
                else self._parse_rss_item(elem, idx=idx, source_label=source_label)
            )
            if parsed is not None:
                parsed_entries.append(parsed)
        return parsed_entries

    def _parse_atom_entry(
        self,
        entry: ET.Element,
        *,
        idx: int,
        source_label: str,
    ) -> _ParsedFeedEntry | None:
        raw_id = _find_first_text(entry, [f"{{{_ATOM_NS}}}id", "id"])
        canonical_url = ""
        pdf_url: str | None = None
        for link_el in list(entry.findall(f"{{{_ATOM_NS}}}link")) + list(entry.findall("link")):
            href = (link_el.attrib.get("href") or "").strip()
            if not href:
                continue
            if (link_el.attrib.get("type") or "").lower() == "application/pdf":
                if pdf_url is None:
                    pdf_url = href
                continue
            rel = (link_el.attrib.get("rel") or "alternate").lower()
            if rel == "alternate" and not canonical_url or not canonical_url:
                canonical_url = href
        if not canonical_url and raw_id.startswith(("http://", "https://")):
            canonical_url = raw_id

        authors = _extract_cleaned_authors(
            list(entry.findall(f"{{{_ATOM_NS}}}author/{{{_ATOM_NS}}}name"))
            + list(entry.findall("author/name"))
            + list(entry.findall(f"{{{_DC_NS}}}creator"))
        )
        return _build_feed_entry(
            idx=idx,
            source_label=source_label,
            raw_title=_find_first_text(entry, [f"{{{_ATOM_NS}}}title", "title"]),
            raw_abstract=_find_first_text(
                entry,
                [
                    f"{{{_ATOM_NS}}}summary",
                    f"{{{_ATOM_NS}}}content",
                    "summary",
                    "content",
                    f"{{{_DC_NS}}}description",
                ],
            ),
            raw_date=_find_first_text(
                entry,
                [
                    f"{{{_ATOM_NS}}}published",
                    f"{{{_ATOM_NS}}}updated",
                    "published",
                    "updated",
                    f"{{{_PRISM_NS}}}publicationDate",
                    f"{{{_DC_NS}}}date",
                ],
            ),
            canonical_url=canonical_url,
            fallback_id=raw_id.strip(),
            authors=authors,
            doi_candidates=(
                _find_first_text(entry, [f"{{{_PRISM_NS}}}doi", f"{{{_DC_NS}}}identifier"]),
                raw_id,
                canonical_url,
            ),
            arxiv_candidates=(raw_id, canonical_url),
            open_access_url=pdf_url,
        )

    def _parse_rss_item(
        self,
        item: ET.Element,
        *,
        idx: int,
        source_label: str,
    ) -> _ParsedFeedEntry | None:
        guid = _find_first_text(item, ["guid"])
        link = _find_first_text(item, ["link", f"{{{_RSS1_NS}}}link"])
        rdf_about = (item.attrib.get(f"{{{_RDF_NS}}}about") or "").strip()
        canonical_url = (
            link
            or (guid if guid.startswith(("http://", "https://")) else "")
            or rdf_about
        )
        authors = _extract_cleaned_authors(
            list(item.findall(f"{{{_DC_NS}}}creator")) + list(item.findall("author"))
        )
        pdf_url: str | None = None
        for enclosure_el in item.findall("enclosure"):
            enclosure_url = (enclosure_el.attrib.get("url") or "").strip()
            enclosure_type = (enclosure_el.attrib.get("type") or "").lower()
            if enclosure_url and enclosure_type == "application/pdf":
                pdf_url = enclosure_url
                break
        return _build_feed_entry(
            idx=idx,
            source_label=source_label,
            raw_title=_find_first_text(
                item, ["title", f"{{{_RSS1_NS}}}title", f"{{{_DC_NS}}}title"]
            ),
            raw_abstract=_find_first_text(
                item,
                [
                    "description",
                    f"{{{_RSS1_NS}}}description",
                    f"{{{_CONTENT_NS}}}encoded",
                    f"{{{_DC_NS}}}description",
                ],
            ),
            raw_date=_find_first_text(
                item,
                ["pubDate", f"{{{_PRISM_NS}}}publicationDate", f"{{{_DC_NS}}}date"],
            ),
            canonical_url=canonical_url,
            fallback_id=(guid or rdf_about).strip(),
            authors=authors,
            doi_candidates=(
                _find_first_text(item, [f"{{{_PRISM_NS}}}doi"]),
                _find_first_text(item, [f"{{{_DC_NS}}}identifier"]),
                guid,
                canonical_url,
            ),
            arxiv_candidates=(guid, canonical_url),
            open_access_url=pdf_url,
        )
