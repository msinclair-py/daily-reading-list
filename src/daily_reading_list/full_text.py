"""3-tier full-text extraction cascade and Paper section inspection model."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import TypedDict

import httpx

from daily_reading_list.domain import Paper
from daily_reading_list.pdf_cache import PdfCache
from daily_reading_list.section_parsers import (
    PaperSection,
    SectionPayload,
    normalize_heading_title,
    parse_jats_xml_sections,
    parse_pdf_sections,
    parse_semantic_html_sections,
)
from daily_reading_list.sources._common import (
    arxiv_pdf_url,
    collapse_whitespace,
    is_structured_xml_url,
)

FULL_TEXT_INLINE_CHAR_THRESHOLD = 4_000
MAX_INLINE_FULL_TEXT_CHARS = 16_000
_SEARCH_MATCH_LIMIT = 5
_SEARCH_SNIPPET_RADIUS = 120

_GATED_URL_MARKERS = (
    "/captcha",
    "/challenge",
    "/institutional-login",
    "/login",
    "/paywall",
    "/sign-in",
    "/signin",
    "cf_chl",
    "shibboleth",
)
_GATED_HTML_MARKERS = (
    "_cf_chl",
    "access through your institution",
    "buy this article",
    "cf-turnstile",
    "challenges.cloudflare.com",
    "enable javascript and cookies to continue",
    "g-recaptcha",
    "hcaptcha",
    "institutional login",
    "purchase this article",
    "sign in through your institution",
    "sign in to access",
    "subscribe to read",
    'type="password"',
    "type='password'",
    "verify you are human",
)


class SectionTocEntry(TypedDict):
    section_id: str
    index: int
    heading: str
    char_count: int


class AvailableSectionSummary(TypedDict):
    section_id: str
    heading: str


class ReadSectionSuccess(TypedDict):
    section_id: str
    heading: str
    content: str


class ReadSectionNotFound(TypedDict):
    error: str
    available_sections: list[AvailableSectionSummary]


class SearchMatch(TypedDict):
    section_id: str
    heading: str
    snippet: str


class SearchPaperResult(TypedDict):
    query: str
    matches: list[SearchMatch]


@dataclass(frozen=True)
class _ScoredParagraph:
    neg_hit_count: int
    order: int
    section: PaperSection
    paragraph: str


@dataclass(frozen=True)
class TrimmedInlineFullText:
    """Deterministically budgeted inline full-text sections for single-pass synthesis."""

    sections: list[SectionPayload]
    truncated: bool


@dataclass(frozen=True)
class PdfSaveContext:
    """Pairs the local PDF cache with the active run timestamp for non-dry runs."""

    cache: PdfCache
    now: datetime

    def store_paper_pdf(self, paper_id: str, pdf_bytes: bytes) -> None:
        self.cache.store(paper_id, pdf_bytes, now=self.now)


@dataclass(frozen=True)
class ExtractedFullText:
    """Resolved full-text Paper sections for an isolated Summarizer run."""

    sections: tuple[PaperSection, ...]

    @property
    def total_chars(self) -> int:
        return sum(len(section.heading) + len(section.content) for section in self.sections)

    @property
    def exceeds_inline_threshold(self) -> bool:
        return self.total_chars > FULL_TEXT_INLINE_CHAR_THRESHOLD

    def table_of_contents(self) -> list[SectionTocEntry]:
        return [
            SectionTocEntry(
                section_id=section.section_id,
                index=idx,
                heading=section.heading,
                char_count=section.char_count,
            )
            for idx, section in enumerate(self.sections, start=1)
        ]

    def read_section(self, section: str) -> ReadSectionSuccess | ReadSectionNotFound:
        query = section.strip()
        lowered = query.lower()
        normalized_query = normalize_heading_title(query)
        matched: PaperSection | None = None

        for idx, candidate in enumerate(self.sections, start=1):
            if lowered in {candidate.section_id.lower(), str(idx)}:
                matched = candidate
                break
            if candidate.heading.lower() == lowered:
                matched = candidate
                break
            if normalized_query and normalize_heading_title(candidate.heading) == normalized_query:
                matched = candidate
                break

        if matched is None and lowered:
            for candidate in self.sections:
                if lowered in candidate.heading.lower() or (
                    normalized_query
                    and normalized_query in normalize_heading_title(candidate.heading)
                ):
                    matched = candidate
                    break

        if matched is None:
            return ReadSectionNotFound(
                error=f"Section '{section}' was not found.",
                available_sections=[
                    AvailableSectionSummary(
                        section_id=item.section_id,
                        heading=item.heading,
                    )
                    for item in self.sections
                ],
            )

        return ReadSectionSuccess(
            section_id=matched.section_id,
            heading=matched.heading,
            content=matched.content,
        )

    def search(self, query: str) -> SearchPaperResult:
        cleaned_query = collapse_whitespace(query)
        if not cleaned_query:
            return SearchPaperResult(query=query, matches=[])

        lowered_query = cleaned_query.lower()
        matches: list[SearchMatch] = []

        for section in self.sections:
            haystack = section.content
            lowered_haystack = haystack.lower()
            search_start = 0
            while len(matches) < _SEARCH_MATCH_LIMIT:
                pos = lowered_haystack.find(lowered_query, search_start)
                if pos == -1:
                    break
                matches.append(
                    SearchMatch(
                        section_id=section.section_id,
                        heading=section.heading,
                        snippet=_extract_snippet(
                            haystack,
                            start=pos,
                            end=pos + len(cleaned_query),
                        ),
                    )
                )
                search_start = pos + max(1, len(cleaned_query))
            if len(matches) >= _SEARCH_MATCH_LIMIT:
                break

        if not matches:
            terms = [term for term in lowered_query.split() if len(term) >= 2]
            if len(terms) >= 2:
                scored: list[_ScoredParagraph] = []
                para_order = 0
                for section in self.sections:
                    for para in section.content.split("\n\n"):
                        para_order += 1
                        lowered_para = para.lower()
                        hit_count = sum(1 for term in terms if term in lowered_para)
                        if hit_count >= 2:
                            scored.append(
                                _ScoredParagraph(
                                    neg_hit_count=-hit_count,
                                    order=para_order,
                                    section=section,
                                    paragraph=para,
                                )
                            )
                scored.sort(key=lambda item: (item.neg_hit_count, item.order))
                for candidate in scored[:_SEARCH_MATCH_LIMIT]:
                    first_term_pos = min(
                        (
                            candidate.paragraph.lower().find(term)
                            for term in terms
                            if candidate.paragraph.lower().find(term) != -1
                        ),
                        default=0,
                    )
                    matches.append(
                        SearchMatch(
                            section_id=candidate.section.section_id,
                            heading=candidate.section.heading,
                            snippet=_extract_snippet(
                                candidate.paragraph,
                                start=first_term_pos,
                                end=first_term_pos + len(terms[0]),
                            ),
                        )
                    )

        return SearchPaperResult(query=cleaned_query, matches=matches)

    def trimmed_inline_sections(self) -> TrimmedInlineFullText:
        if not self.sections:
            return TrimmedInlineFullText(sections=[], truncated=False)
        lengths = [len(section.content) for section in self.sections]
        if sum(lengths) <= MAX_INLINE_FULL_TEXT_CHARS:
            return TrimmedInlineFullText(
                sections=[section.to_prompt_dict() for section in self.sections],
                truncated=False,
            )

        budgets = _allocate_section_budgets(lengths, max_total_chars=MAX_INLINE_FULL_TEXT_CHARS)
        trimmed_payloads: list[SectionPayload] = []
        for section, budget in zip(self.sections, budgets, strict=True):
            trimmed_section = (
                section
                if len(section.content) <= budget
                else PaperSection(
                    section_id=section.section_id,
                    heading=section.heading,
                    content=_trim_text_to_budget(section.content, budget),
                )
            )
            trimmed_payloads.append(trimmed_section.to_prompt_dict())
        return TrimmedInlineFullText(sections=trimmed_payloads, truncated=True)


def _extract_snippet(text: str, *, start: int, end: int) -> str:
    left = max(0, start - _SEARCH_SNIPPET_RADIUS)
    right = min(len(text), end + _SEARCH_SNIPPET_RADIUS)
    prefix = "..." if left > 0 else ""
    suffix = "..." if right < len(text) else ""
    return f"{prefix}{text[left:right].strip()}{suffix}"


def _trim_text_to_budget(text: str, budget: int) -> str:
    marker = " [...trimmed]"
    if len(text) <= budget:
        return text
    usable = max(32, budget - len(marker))
    candidate = text[:usable].rstrip()
    last_space = candidate.rfind(" ")
    if last_space >= usable // 2:
        candidate = candidate[:last_space].rstrip()
    return f"{candidate}{marker}"


def _allocate_section_budgets(lengths: list[int], *, max_total_chars: int) -> list[int]:
    count = len(lengths)
    budgets = [0] * count
    unresolved = set(range(count))
    remaining = max(count * 64, max_total_chars)

    while unresolved:
        share = remaining // len(unresolved)
        newly_fixed = [idx for idx in unresolved if lengths[idx] <= share]
        if not newly_fixed:
            for idx in sorted(unresolved):
                budgets[idx] = share
            break
        for idx in newly_fixed:
            budgets[idx] = lengths[idx]
            remaining -= lengths[idx]
            unresolved.remove(idx)
    return budgets


def _is_gated_response(response: httpx.Response, *, body_text: str | None = None) -> bool:
    final_url = str(response.url).lower()
    if any(marker in final_url for marker in _GATED_URL_MARKERS):
        return True
    if body_text is None:
        return False
    lowered = body_text[:32_000].lower()
    return any(marker in lowered for marker in _GATED_HTML_MARKERS)


def _try_extract_pdf_bytes(
    pdf_bytes: bytes,
    *,
    paper: Paper,
    pdf_save: PdfSaveContext | None,
) -> ExtractedFullText | None:
    sections = parse_pdf_sections(pdf_bytes, paper_title=paper.title)
    if not sections:
        return None
    if pdf_save is not None:
        pdf_save.store_paper_pdf(paper.paper_id, pdf_bytes)
    return ExtractedFullText(sections=sections)


def resolve_paper_full_text(
    *,
    client: httpx.Client,
    paper: Paper,
    pdf_save: PdfSaveContext | None = None,
) -> ExtractedFullText | None:
    """Resolve full text via the 3-tier cascade: HTML/JATS XML -> OA PDF -> None (Abstract Only)."""
    tried_urls: set[str] = set()

    # Tier 1: Structured semantic HTML or JATS XML
    tier1_urls: list[str] = []
    if paper.structured_url:
        tier1_urls.append(paper.structured_url)
    if (
        paper.open_access_url
        and paper.open_access_url not in tier1_urls
        and (
            "/html/" in paper.open_access_url.lower()
            or is_structured_xml_url(paper.open_access_url)
        )
    ):
        tier1_urls.append(paper.open_access_url)

    for url in tier1_urls:
        tried_urls.add(url)
        try:
            response = client.get(url, follow_redirects=True)
        except httpx.HTTPError:
            continue
        if response.status_code >= 400:
            continue
        if response.content.lstrip().startswith(b"%PDF-"):
            extracted_pdf = _try_extract_pdf_bytes(
                response.content,
                paper=paper,
                pdf_save=pdf_save,
            )
            if extracted_pdf is not None:
                return extracted_pdf
            continue

        body = response.text
        if _is_gated_response(response, body_text=body):
            continue

        content_type = response.headers.get("content-type", "").lower()
        stripped = body.lstrip()
        looks_like_xml = (
            "xml" in content_type
            or is_structured_xml_url(url)
            or stripped.startswith("<?xml")
            or stripped.startswith("<article")
        ) and not stripped.lower().startswith("<!doctype html")

        sections = (
            parse_jats_xml_sections(body)
            if looks_like_xml
            else parse_semantic_html_sections(body)
        )
        if sections:
            return ExtractedFullText(sections=sections)

    # Tier 2: Open-access PDF download to local cache + pymupdf heuristic extraction
    tier2_urls: list[str] = []
    for candidate in (
        paper.open_access_url,
        arxiv_pdf_url(paper.arxiv_id) if paper.arxiv_id else None,
    ):
        if candidate and candidate not in tried_urls and candidate not in tier2_urls:
            tier2_urls.append(candidate)

    for pdf_url in tier2_urls:
        tried_urls.add(pdf_url)
        try:
            response = client.get(pdf_url, follow_redirects=True)
        except httpx.HTTPError:
            continue
        if response.status_code >= 400 or _is_gated_response(response):
            continue
        extracted_pdf = _try_extract_pdf_bytes(
            response.content,
            paper=paper,
            pdf_save=pdf_save,
        )
        if extracted_pdf is not None:
            return extracted_pdf

    # Tier 3: Graceful degradation to Abstract Only
    return None
