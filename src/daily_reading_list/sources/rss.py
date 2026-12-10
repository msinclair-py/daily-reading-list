"""Generic RSS 2.0, RSS 1.0 (RDF), and Atom 1.0 Source with local Topic matching."""

from __future__ import annotations

import email.utils
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from urllib.parse import urlparse

import httpx

from daily_reading_list.config import RssFeedConfig
from daily_reading_list.domain import DateWindow, Paper, Topic
from daily_reading_list.sources._common import (
    clean_scholarly_text,
    collapse_whitespace,
    discover_across_topics,
    extract_arxiv_id,
    format_venue_source_label,
    normalize_doi,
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
    paper_id: str
    title: str
    authors: list[str]
    published_date: date
    published_dt: datetime | None
    source_label: str
    abstract: str
    canonical_url: str
    doi: str | None
    arxiv_id: str | None
    open_access_url: str | None

    def within_window(self, window: DateWindow) -> bool:
        start_utc = window.start.astimezone(UTC)
        end_utc = window.end.astimezone(UTC)
        if self.published_dt is not None:
            return start_utc <= self.published_dt <= end_utc
        return start_utc.date() <= self.published_date <= end_utc.date()

    def sort_key(self) -> tuple[float, int]:
        if self.published_dt is not None:
            ts = self.published_dt.timestamp()
        else:
            ts = datetime(
                self.published_date.year,
                self.published_date.month,
                self.published_date.day,
                tzinfo=UTC,
            ).timestamp()
        return (-ts, self.order_index)

    def to_paper(self, topic_name: str) -> Paper:
        return Paper(
            paper_id=self.paper_id,
            title=self.title,
            authors=self.authors,
            published_date=self.published_date,
            source=self.source_label,
            abstract=self.abstract,
            canonical_url=self.canonical_url,
            candidate_topics=[topic_name],
            doi=self.doi,
            arxiv_id=self.arxiv_id,
            open_access_url=self.open_access_url,
        )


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


def _parse_feed_timestamp(raw: str) -> tuple[date, datetime | None] | None:
    cleaned = raw.strip()
    if not cleaned:
        return None

    # Date-only ISO string (YYYY-MM-DD)
    if len(cleaned) == 10 and cleaned[4] == "-" and cleaned[7] == "-":
        try:
            return date.fromisoformat(cleaned), None
        except ValueError:
            pass

    # ISO-8601 datetime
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

    # RFC 2822 / RSS pubDate
    try:
        rfc_dt = email.utils.parsedate_to_datetime(cleaned)
        if rfc_dt.tzinfo is None:
            rfc_dt = rfc_dt.replace(tzinfo=UTC)
        else:
            rfc_dt = rfc_dt.astimezone(UTC)
        return rfc_dt.date(), rfc_dt
    except (TypeError, ValueError):
        return None


class RssSource:
    """Fetches a configured RSS or Atom feed once per run and matches Topic keywords locally."""

    def __init__(self, client: httpx.Client, *, feed: RssFeedConfig) -> None:
        self._client = client
        self._feed = feed

    def discover_papers(
        self,
        *,
        topics: Sequence[Topic],
        window: DateWindow,
        candidate_limit: int,
    ) -> list[Paper]:
        response = self._client.get(self._feed.url)
        response.raise_for_status()
        entries = self._parse_feed(response.text)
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
            combined = f"{entry.title}\n{entry.abstract}"
            if not topic.matches_text(combined):
                continue
            if topic.excludes_text(combined):
                continue
            if entry.paper_id in seen_in_topic:
                continue
            seen_in_topic.add(entry.paper_id)
            matched.append(entry.to_paper(topic.name))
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
            channel = root.find(f"{{{_RSS1_NS}}}channel") or root.find("channel")
            feed_title = (
                _find_first_text(channel, [f"{{{_RSS1_NS}}}title", "title"])
                if channel is not None
                else ""
            )
            raw_items = root.findall(f"{{{_RSS1_NS}}}item") or root.findall("item")
            is_atom = False
        else:
            channel = root.find("channel")
            feed_title = _find_first_text(channel, ["title"]) if channel is not None else ""
            raw_items = channel.findall("item") if channel is not None else root.findall(".//item")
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
        title = clean_scholarly_text(
            _find_first_text(entry, [f"{{{_ATOM_NS}}}title", "title"])
        )
        abstract = clean_scholarly_text(
            _find_first_text(
                entry,
                [
                    f"{{{_ATOM_NS}}}summary",
                    f"{{{_ATOM_NS}}}content",
                    "summary",
                    "content",
                    f"{{{_DC_NS}}}description",
                ],
            )
        )
        if not title or not abstract:
            return None

        date_raw = _find_first_text(
            entry,
            [
                f"{{{_ATOM_NS}}}published",
                f"{{{_ATOM_NS}}}updated",
                "published",
                "updated",
                f"{{{_PRISM_NS}}}publicationDate",
                f"{{{_DC_NS}}}date",
            ],
        )
        parsed_time = _parse_feed_timestamp(date_raw)
        if parsed_time is None:
            return None
        pub_date, pub_dt = parsed_time

        raw_id = _find_first_text(entry, [f"{{{_ATOM_NS}}}id", "id"])
        canonical_url = ""
        oa_pdf_url: str | None = None
        for link_el in list(entry.findall(f"{{{_ATOM_NS}}}link")) + list(entry.findall("link")):
            href = (link_el.attrib.get("href") or "").strip()
            if not href:
                continue
            rel = (link_el.attrib.get("rel") or "alternate").lower()
            media_type = (link_el.attrib.get("type") or "").lower()
            if media_type == "application/pdf":
                oa_pdf_url = oa_pdf_url or href
            elif rel == "alternate" and not canonical_url:
                canonical_url = href
            elif not canonical_url:
                canonical_url = href

        if not canonical_url and raw_id.startswith(("http://", "https://")):
            canonical_url = raw_id
        if not canonical_url:
            return None

        authors = [
            collapse_whitespace(name_el.text)
            for name_el in (
                list(entry.findall(f"{{{_ATOM_NS}}}author/{{{_ATOM_NS}}}name"))
                + list(entry.findall("author/name"))
                + list(entry.findall(f"{{{_DC_NS}}}creator"))
            )
            if name_el.text and name_el.text.strip()
        ]

        doi_raw = _find_first_text(
            entry,
            [f"{{{_PRISM_NS}}}doi", f"{{{_DC_NS}}}identifier"],
        )
        doi = normalize_doi(doi_raw) or normalize_doi(raw_id) or normalize_doi(canonical_url)
        arxiv_id = extract_arxiv_id(raw_id, canonical_url, doi)
        paper_id = self._resolve_paper_id(
            arxiv_id=arxiv_id,
            doi=doi,
            raw_id=raw_id,
            canonical_url=canonical_url,
        )

        return _ParsedFeedEntry(
            order_index=idx,
            paper_id=paper_id,
            title=title,
            authors=authors,
            published_date=pub_date,
            published_dt=pub_dt,
            source_label=source_label,
            abstract=abstract,
            canonical_url=canonical_url,
            doi=doi,
            arxiv_id=arxiv_id,
            open_access_url=oa_pdf_url,
        )

    def _parse_rss_item(
        self,
        item: ET.Element,
        *,
        idx: int,
        source_label: str,
    ) -> _ParsedFeedEntry | None:
        title = clean_scholarly_text(
            _find_first_text(item, ["title", f"{{{_RSS1_NS}}}title", f"{{{_DC_NS}}}title"])
        )
        abstract = clean_scholarly_text(
            _find_first_text(
                item,
                [
                    "description",
                    f"{{{_RSS1_NS}}}description",
                    f"{{{_CONTENT_NS}}}encoded",
                    f"{{{_DC_NS}}}description",
                ],
            )
        )
        if not title or not abstract:
            return None

        date_raw = _find_first_text(
            item,
            [
                "pubDate",
                f"{{{_PRISM_NS}}}publicationDate",
                f"{{{_DC_NS}}}date",
            ],
        )
        parsed_time = _parse_feed_timestamp(date_raw)
        if parsed_time is None:
            return None
        pub_date, pub_dt = parsed_time

        guid = _find_first_text(item, ["guid"])
        link = _find_first_text(item, ["link", f"{{{_RSS1_NS}}}link"])
        rdf_about = (item.attrib.get(f"{{{_RDF_NS}}}about") or "").strip()
        canonical_url = link or (
            guid if guid.startswith(("http://", "https://")) else ""
        ) or rdf_about
        if not canonical_url:
            return None

        authors: list[str] = []
        for author_el in (
            list(item.findall(f"{{{_DC_NS}}}creator"))
            + list(item.findall("author"))
        ):
            if author_el.text and author_el.text.strip():
                authors.append(collapse_whitespace(author_el.text))

        doi = (
            normalize_doi(_find_first_text(item, [f"{{{_PRISM_NS}}}doi"]))
            or normalize_doi(_find_first_text(item, [f"{{{_DC_NS}}}identifier"]))
            or normalize_doi(guid)
            or normalize_doi(canonical_url)
        )
        arxiv_id = extract_arxiv_id(guid, canonical_url, doi)
        paper_id = self._resolve_paper_id(
            arxiv_id=arxiv_id,
            doi=doi,
            raw_id=guid or rdf_about,
            canonical_url=canonical_url,
        )

        return _ParsedFeedEntry(
            order_index=idx,
            paper_id=paper_id,
            title=title,
            authors=authors,
            published_date=pub_date,
            published_dt=pub_dt,
            source_label=source_label,
            abstract=abstract,
            canonical_url=canonical_url,
            doi=doi,
            arxiv_id=arxiv_id,
            open_access_url=None,
        )

    @staticmethod
    def _resolve_paper_id(
        *,
        arxiv_id: str | None,
        doi: str | None,
        raw_id: str,
        canonical_url: str,
    ) -> str:
        if arxiv_id:
            return arxiv_id
        if doi:
            return f"doi:{doi}"
        fallback = (raw_id.strip() or canonical_url.strip()).lower()
        return f"rss:{fallback}"
