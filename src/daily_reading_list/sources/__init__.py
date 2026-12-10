"""Uniform Source discovery protocol and Source factory."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import httpx

from daily_reading_list.config import RssFeedConfig
from daily_reading_list.domain import DateWindow, Paper, Topic
from daily_reading_list.sources._common import (
    clean_scholarly_text,
    collapse_whitespace,
    compute_fetch_page_size,
    discover_across_topics,
    extract_arxiv_id,
    format_or_keyword_query,
    format_venue_source_label,
    normalize_arxiv_base_id,
    normalize_doi,
)
from daily_reading_list.sources.arxiv import ArxivSource
from daily_reading_list.sources.europe_pmc import EuropePmcSource
from daily_reading_list.sources.openalex import OpenAlexSource
from daily_reading_list.sources.rss import RssSource


class Source(Protocol):
    """Uniform Source interface for discovering newly published Papers across Topics."""

    def discover_papers(
        self,
        *,
        topics: Sequence[Topic],
        window: DateWindow,
        candidate_limit: int,
    ) -> list[Paper]: ...


def build_sources(
    *,
    client: httpx.Client,
    mailto: str | None,
    rss_feeds: Sequence[RssFeedConfig],
) -> list[Source]:
    sources: list[Source] = [
        ArxivSource(client),
        OpenAlexSource(client, mailto=mailto),
        EuropePmcSource(client, mailto=mailto),
    ]
    sources.extend(RssSource(client, feed=feed) for feed in rss_feeds)
    return sources


__all__ = [
    "ArxivSource",
    "EuropePmcSource",
    "OpenAlexSource",
    "RssSource",
    "Source",
    "build_sources",
    "clean_scholarly_text",
    "collapse_whitespace",
    "compute_fetch_page_size",
    "discover_across_topics",
    "extract_arxiv_id",
    "format_or_keyword_query",
    "format_venue_source_label",
    "normalize_arxiv_base_id",
    "normalize_doi",
]
