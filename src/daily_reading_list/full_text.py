"""3-tier full-text extraction cascade (structured HTML/JATS XML, pymupdf PDF, Abstract Only)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from html.parser import HTMLParser
from pathlib import Path
import re
import statistics
from typing import Any, Literal
import xml.etree.ElementTree as ET

import httpx
import pymupdf

from daily_reading_list.domain import Paper
from daily_reading_list.pdf_cache import PdfCache
from daily_reading_list.sources._common import collapse_whitespace

FULL_TEXT_INLINE_CHAR_THRESHOLD = 4_000
MAX_INLINE_FULL_TEXT_CHARS = 16_000
_DEFAULT_READ_SECTION_MAX_CHARS = 12_000
_SEARCH_SNIPPET_RADIUS = 120

_PMCID_RE = re.compile(r"\b(PMC\d+)\b", flags=re.IGNORECASE)
_HEADING_PREFIX_RE = re.compile(
    r"^(?:section\s+)?(?:[0-9]+(?:\.[0-9]+)*|[ivxlcdm]+|[a-z])(?:[.):\s-]+)\s*",
    flags=re.IGNORECASE,
)
_NUMBERED_HEADING_RE = re.compile(
    r"^(?:[1-9]\d*(?:\.\d+)*|[IVXLC]+\.)(?:[.):\s-]+)[A-Z][A-Za-z0-9,:;/()&'\" -]{1,85}$"
)
_PAGE_NUMBER_RE = re.compile(r"^(?:page\s+)?\d{1,4}$", flags=re.IGNORECASE)

_BACKMATTER_TITLES = frozenset(
    {
        "acknowledgment",
        "acknowledgments",
        "acknowledgement",
        "acknowledgements",
        "bibliography",
        "literature cited",
        "reference",
        "references",
        "references and notes",
        "works cited",
    }
)
_BACKMATTER_SEC_TYPES = frozenset(
    {
        "ack",
        "acknowledgments",
        "acknowledgements",
        "bibliography",
        "ref-list",
        "references",
    }
)
_CANONICAL_BODY_HEADINGS = frozenset(
    {
        "abstract",
        "appendix",
        "approach",
        "architecture",
        "background",
        "conclusion",
        "conclusions",
        "discussion",
        "experimental results",
        "experimental setup",
        "experiments",
        "introduction",
        "limitations",
        "materials and methods",
        "method",
        "methodology",
        "methods",
        "model",
        "preliminaries",
        "related work",
        "results",
        "results and discussion",
        "results and limitations",
        "summary",
        "supplementary material",
    }
)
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


@dataclass(frozen=True)
class PaperSection:
    """A named, cleaned logical section extracted from a Paper's full text."""

    section_id: str
    heading: str
    content: str

    @property
    def char_count(self) -> int:
        return len(self.content)

    def to_prompt_dict(self) -> dict[str, str]:
        return {
            "section_id": self.section_id,
            "heading": self.heading,
            "content": self.content,
        }


@dataclass(frozen=True)
class ExtractedFullText:
    """Resolved full-text document sections for an isolated Summarizer run."""

    source_kind: Literal["html", "jats_xml", "pdf"]
    source_url: str
    sections: tuple[PaperSection, ...]
    cached_pdf_path: Path | None = None

    @property
    def total_chars(self) -> int:
        return sum(len(section.heading) + len(section.content) for section in self.sections)

    @property
    def exceeds_inline_threshold(self) -> bool:
        return self.total_chars > FULL_TEXT_INLINE_CHAR_THRESHOLD

    def table_of_contents(self) -> list[dict[str, Any]]:
        return [
            {
                "section_id": section.section_id,
                "index": idx,
                "heading": section.heading,
                "char_count": section.char_count,
            }
            for idx, section in enumerate(self.sections, start=1)
        ]

    def read_section(
        self,
        section: str,
        *,
        max_chars: int = _DEFAULT_READ_SECTION_MAX_CHARS,
    ) -> dict[str, Any]:
        query = section.strip()
        lowered = query.lower()
        normalized_query = _normalize_heading_title(query)
        matched: PaperSection | None = None

        for idx, candidate in enumerate(self.sections, start=1):
            if lowered in {candidate.section_id.lower(), str(idx)}:
                matched = candidate
                break
            if candidate.heading.lower() == lowered:
                matched = candidate
                break
            if normalized_query and _normalize_heading_title(candidate.heading) == normalized_query:
                matched = candidate
                break

        if matched is None and lowered:
            for candidate in self.sections:
                if lowered in candidate.heading.lower() or (
                    normalized_query and normalized_query in _normalize_heading_title(candidate.heading)
                ):
                    matched = candidate
                    break

        if matched is None:
            return {
                "error": f"Section '{section}' was not found.",
                "available_sections": [
                    {"section_id": item.section_id, "heading": item.heading}
                    for item in self.sections
                ],
            }

        effective_limit = max(200, max_chars)
        if len(matched.content) <= effective_limit:
            content = matched.content
            truncated = False
        else:
            content = _trim_text_to_budget(matched.content, effective_limit)
            truncated = True

        return {
            "section_id": matched.section_id,
            "heading": matched.heading,
            "content": content,
            "truncated": truncated,
        }

    def search(self, query: str, *, max_matches: int = 5) -> dict[str, Any]:
        cleaned_query = collapse_whitespace(query)
        if not cleaned_query:
            return {"query": query, "matches": []}

        cap = max(1, min(max_matches, 20))
        lowered_query = cleaned_query.lower()
        matches: list[dict[str, str]] = []

        for section in self.sections:
            haystack = section.content
            lowered_haystack = haystack.lower()
            search_start = 0
            while len(matches) < cap:
                pos = lowered_haystack.find(lowered_query, search_start)
                if pos == -1:
                    break
                matches.append(
                    {
                        "section_id": section.section_id,
                        "heading": section.heading,
                        "snippet": _extract_snippet(
                            haystack,
                            start=pos,
                            end=pos + len(cleaned_query),
                        ),
                    }
                )
                search_start = pos + max(1, len(cleaned_query))
            if len(matches) >= cap:
                break

        if not matches:
            terms = [term for term in lowered_query.split() if len(term) >= 2]
            if len(terms) >= 2:
                scored_paragraphs: list[tuple[int, int, PaperSection, str]] = []
                para_order = 0
                for section in self.sections:
                    for para in section.content.split("\n\n"):
                        para_order += 1
                        lowered_para = para.lower()
                        hit_count = sum(1 for term in terms if term in lowered_para)
                        if hit_count >= 2:
                            scored_paragraphs.append((-hit_count, para_order, section, para))
                scored_paragraphs.sort(key=lambda item: (item[0], item[1]))
                for _, _, section, para in scored_paragraphs[:cap]:
                    first_term_pos = min(
                        (
                            para.lower().find(term)
                            for term in terms
                            if para.lower().find(term) != -1
                        ),
                        default=0,
                    )
                    matches.append(
                        {
                            "section_id": section.section_id,
                            "heading": section.heading,
                            "snippet": _extract_snippet(
                                para,
                                start=first_term_pos,
                                end=first_term_pos + len(terms[0]),
                            ),
                        }
                    )

        return {"query": cleaned_query, "matches": matches}

    def trimmed_inline_sections(
        self,
        *,
        max_total_chars: int = MAX_INLINE_FULL_TEXT_CHARS,
    ) -> tuple[list[dict[str, str]], bool]:
        if not self.sections:
            return [], False
        lengths = [len(section.content) for section in self.sections]
        if sum(lengths) <= max_total_chars:
            return [section.to_prompt_dict() for section in self.sections], False

        budgets = _allocate_section_budgets(lengths, max_total_chars=max_total_chars)
        trimmed_payloads: list[dict[str, str]] = []
        for section, budget in zip(self.sections, budgets, strict=True):
            content = (
                section.content
                if len(section.content) <= budget
                else _trim_text_to_budget(section.content, budget)
            )
            trimmed_payloads.append(
                {
                    "section_id": section.section_id,
                    "heading": section.heading,
                    "content": content,
                }
            )
        return trimmed_payloads, True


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


def _local_tag(tag: str) -> str:
    if "}" in tag:
        return tag.split("}", maxsplit=1)[1]
    return tag


def _normalize_heading_title(heading: str) -> str:
    collapsed = collapse_whitespace(heading).strip(" .:-")
    stripped = _HEADING_PREFIX_RE.sub("", collapsed).strip(" .:-").lower()
    return stripped or collapsed.lower()


def _is_backmatter_section(heading: str, *, sec_type: str = "") -> bool:
    if sec_type.strip().lower() in _BACKMATTER_SEC_TYPES:
        return True
    normalized = _normalize_heading_title(heading)
    return normalized in _BACKMATTER_TITLES


def _is_reference_list_heading(heading: str) -> bool:
    return _normalize_heading_title(heading) in {
        "bibliography",
        "literature cited",
        "reference",
        "references",
        "references and notes",
        "works cited",
    }


def _is_abstract_heading(heading: str) -> bool:
    return _normalize_heading_title(heading) in {"abstract", "summary"}


def _is_gated_response(response: httpx.Response, *, body_text: str | None = None) -> bool:
    final_url = str(response.url).lower()
    if any(marker in final_url for marker in _GATED_URL_MARKERS):
        return True
    if body_text is None:
        return False
    lowered = body_text[:32_000].lower()
    return any(marker in lowered for marker in _GATED_HTML_MARKERS)


def _format_jats_heading(sec: ET.Element, *, fallback: str) -> str:
    label = ""
    title = ""
    for child in sec:
        child_tag = _local_tag(child.tag).lower()
        if child_tag == "label" and not label:
            label = collapse_whitespace("".join(child.itertext()))
        elif child_tag == "title" and not title:
            title = collapse_whitespace("".join(child.itertext()))
    if label and title:
        if title.lower().startswith(label.lower()):
            return title
        sep = " " if label.endswith((".", ":")) else ". "
        return f"{label}{sep}{title}"
    return title or label or fallback


def _collect_jats_sec_paragraphs(sec: ET.Element) -> list[str]:
    paragraphs: list[str] = []
    for child in sec:
        child_tag = _local_tag(child.tag).lower()
        if child_tag in {"label", "title", "ref-list", "ack", "fn-group"}:
            continue
        if child_tag == "sec":
            sub_heading = _format_jats_heading(child, fallback="")
            if _is_backmatter_section(
                sub_heading,
                sec_type=child.attrib.get("sec-type", ""),
            ):
                continue
            sub_paras = _collect_jats_sec_paragraphs(child)
            if sub_paras:
                if sub_heading:
                    paragraphs.append(f"{sub_heading}\n" + "\n\n".join(sub_paras))
                else:
                    paragraphs.extend(sub_paras)
        elif child_tag in {"p", "caption", "boxed-text", "disp-quote", "list"}:
            text = collapse_whitespace("".join(child.itertext()))
            if text:
                paragraphs.append(text)
    return paragraphs


def parse_jats_xml_sections(xml_text: str) -> tuple[PaperSection, ...]:
    """Parse JATS XML (such as Europe PMC fullTextXML) into named sections without backmatter."""
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return ()

    body = next((el for el in root.iter() if _local_tag(el.tag).lower() == "body"), None)
    if body is None:
        return ()

    raw_sections: list[tuple[str, str]] = []
    orphan_paragraphs: list[str] = []

    for idx, child in enumerate(body, start=1):
        child_tag = _local_tag(child.tag).lower()
        if child_tag == "sec":
            if orphan_paragraphs:
                raw_sections.append(("Main Text", "\n\n".join(orphan_paragraphs)))
                orphan_paragraphs = []
            heading = _format_jats_heading(child, fallback=f"Section {idx}")
            if _is_abstract_heading(heading) or _is_backmatter_section(
                heading,
                sec_type=child.attrib.get("sec-type", ""),
            ):
                continue
            paragraphs = _collect_jats_sec_paragraphs(child)
            if paragraphs:
                raw_sections.append((heading, "\n\n".join(paragraphs)))
        elif child_tag == "p":
            text = collapse_whitespace("".join(child.itertext()))
            if text:
                orphan_paragraphs.append(text)

    if orphan_paragraphs:
        raw_sections.append(("Main Text", "\n\n".join(orphan_paragraphs)))

    return tuple(
        PaperSection(section_id=f"s{idx}", heading=heading, content=content)
        for idx, (heading, content) in enumerate(raw_sections, start=1)
    )


class _SemanticHtmlSectionParser(HTMLParser):
    _IGNORED_TAGS = frozenset(
        {
            "annotation",
            "aside",
            "footer",
            "form",
            "head",
            "nav",
            "noscript",
            "script",
            "style",
        }
    )
    _IGNORED_CLASSES = frozenset(
        {
            "ltx_abstract",
            "ltx_authors",
            "ltx_bibliography",
            "ltx_dates",
            "ltx_page_footer",
            "ltx_page_header",
        }
    )
    _PARAGRAPH_TAGS = frozenset({"blockquote", "figcaption", "li", "p"})

    def __init__(self) -> None:
        super().__init__()
        self.saw_semantic_container = False
        self._ignore_stack: list[str] = []
        self._active_heading_tag: str | None = None
        self._heading_parts: list[str] = []
        self._active_para_tag: str | None = None
        self._para_parts: list[str] = []
        self.events: list[tuple[str, str, str]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        lower = tag.lower()
        if self._ignore_stack:
            self._ignore_stack.append(lower)
            return

        attr_map = dict(attrs)
        classes = set((attr_map.get("class") or "").split())
        if lower in self._IGNORED_TAGS or (classes & self._IGNORED_CLASSES):
            self._ignore_stack.append(lower)
            return

        if lower in {"article", "main"} or "ltx_document" in classes or "ltx_section" in classes:
            self.saw_semantic_container = True

        if lower in {"h2", "h3", "h4"} and self._active_heading_tag is None:
            self._flush_paragraph()
            self._active_heading_tag = lower
            self._heading_parts = []
            return

        if lower in self._PARAGRAPH_TAGS and self._active_para_tag is None:
            self._active_para_tag = lower
            self._para_parts = []

    def handle_data(self, data: str) -> None:
        if self._ignore_stack:
            return
        if self._active_heading_tag is not None:
            self._heading_parts.append(data)
        elif self._active_para_tag is not None:
            self._para_parts.append(data)

    def handle_endtag(self, tag: str) -> None:
        lower = tag.lower()
        if self._ignore_stack:
            self._ignore_stack.pop()
            return

        if lower == self._active_heading_tag:
            heading_text = collapse_whitespace("".join(self._heading_parts))
            if heading_text:
                self.events.append(("heading", lower, heading_text))
            self._active_heading_tag = None
            self._heading_parts = []
            return

        if lower == self._active_para_tag:
            self._flush_paragraph()

    def _flush_paragraph(self) -> None:
        if self._active_para_tag is None:
            return
        para_text = collapse_whitespace("".join(self._para_parts))
        if para_text:
            self.events.append(("para", self._active_para_tag, para_text))
        self._active_para_tag = None
        self._para_parts = []


def parse_semantic_html_sections(html_text: str) -> tuple[PaperSection, ...]:
    """Parse structured semantic HTML (such as arXiv LaTeXML) into named sections."""
    parser = _SemanticHtmlSectionParser()
    parser.feed(html_text)
    parser.close()

    heading_levels = {level for kind, level, _ in parser.events if kind == "heading"}
    if not parser.saw_semantic_container or not heading_levels:
        return ()
    top_level = "h2" if "h2" in heading_levels else ("h3" if "h3" in heading_levels else "h4")

    sections: list[tuple[str, list[str]]] = []
    current_heading: str | None = None
    current_paragraphs: list[str] = []
    pending_subheading: str | None = None

    for kind, level, text in parser.events:
        if kind == "heading":
            if level == top_level:
                if current_heading is not None and current_paragraphs:
                    sections.append((current_heading, current_paragraphs))
                current_heading = text
                current_paragraphs = []
                pending_subheading = None
            elif current_heading is not None:
                pending_subheading = text
        elif kind == "para" and current_heading is not None:
            if pending_subheading is not None:
                if not _is_backmatter_section(pending_subheading):
                    current_paragraphs.append(f"{pending_subheading}\n{text}")
                pending_subheading = None
            else:
                current_paragraphs.append(text)

    if current_heading is not None and current_paragraphs:
        sections.append((current_heading, current_paragraphs))

    filtered: list[PaperSection] = []
    for heading, paragraphs in sections:
        if _is_abstract_heading(heading) or _is_backmatter_section(heading):
            continue
        content = "\n\n".join(paragraphs).strip()
        if not content:
            continue
        filtered.append(
            PaperSection(
                section_id=f"s{len(filtered) + 1}",
                heading=heading,
                content=content,
            )
        )
    return tuple(filtered)


@dataclass(frozen=True)
class _PdfLine:
    page_index: int
    top: float
    bottom: float
    font_size: float
    text: str


def _extract_pdf_lines(doc: Any) -> list[_PdfLine]:
    lines: list[_PdfLine] = []
    for page_idx, page in enumerate(doc):
        page_dict = page.get_text("dict")
        if not isinstance(page_dict, dict):
            continue
        for block in page_dict.get("blocks", []):
            if not isinstance(block, dict) or block.get("type") != 0:
                continue
            for raw_line in block.get("lines", []):
                if not isinstance(raw_line, dict):
                    continue
                spans = raw_line.get("spans", [])
                if not isinstance(spans, list):
                    continue
                text_parts: list[str] = []
                sizes: list[float] = []
                for span in spans:
                    if not isinstance(span, dict):
                        continue
                    piece = str(span.get("text") or "")
                    text_parts.append(piece)
                    if piece.strip():
                        try:
                            sizes.append(float(span.get("size") or 0.0))
                        except (TypeError, ValueError):
                            pass
                text = collapse_whitespace("".join(text_parts))
                if not text or _PAGE_NUMBER_RE.fullmatch(text):
                    continue
                bbox = raw_line.get("bbox")
                if isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
                    top = float(bbox[1])
                    bottom = float(bbox[3])
                else:
                    top = 0.0
                    bottom = 0.0
                lines.append(
                    _PdfLine(
                        page_index=page_idx,
                        top=top,
                        bottom=bottom,
                        font_size=max(sizes) if sizes else 0.0,
                        text=text,
                    )
                )
    return lines


def _is_pdf_section_heading(
    line: _PdfLine,
    *,
    body_font_size: float,
    normalized_title: str,
) -> bool:
    text = line.text.strip()
    if not text or len(text) > 95:
        return False
    lowered = text.lower()
    if line.page_index == 0 and normalized_title and (
        lowered in normalized_title or normalized_title in lowered
    ):
        return False

    normalized_heading = _normalize_heading_title(text)
    if normalized_heading in _CANONICAL_BODY_HEADINGS or normalized_heading in _BACKMATTER_TITLES:
        return True

    if _NUMBERED_HEADING_RE.fullmatch(text) and not text.endswith("."):
        return True

    if (
        body_font_size > 0.0
        and line.font_size >= body_font_size + 1.2
        and len(text.split()) <= 12
        and not text.endswith(".")
        and (text[0].isupper() or text[0].isdigit())
    ):
        return True

    return False


def _join_pdf_lines_into_paragraphs(lines: list[_PdfLine]) -> str:
    if not lines:
        return ""
    paragraphs: list[str] = []
    current_parts: list[str] = [lines[0].text]
    prev = lines[0]
    for line in lines[1:]:
        line_height = max(prev.bottom - prev.top, prev.font_size, 10.0)
        is_new_para = (
            line.page_index != prev.page_index
            or (line.top - prev.bottom) > line_height * 0.55
        )
        if is_new_para:
            paragraphs.append(collapse_whitespace(" ".join(current_parts)))
            current_parts = [line.text]
        else:
            if current_parts[-1].endswith("-") and len(current_parts[-1]) > 1 and line.text[:1].islower():
                current_parts[-1] = current_parts[-1][:-1] + line.text
            else:
                current_parts.append(line.text)
        prev = line
    if current_parts:
        paragraphs.append(collapse_whitespace(" ".join(current_parts)))
    return "\n\n".join(p for p in paragraphs if p)


def _open_pdf_stream(pdf_bytes: bytes) -> Any:
    loader: Any = pymupdf
    return loader.open(stream=pdf_bytes, filetype="pdf")


def parse_pdf_sections(pdf_bytes: bytes, *, paper_title: str = "") -> tuple[PaperSection, ...]:
    """Extract heuristic sections via pymupdf and strip trailing References/Acknowledgments."""
    if not pdf_bytes.lstrip().startswith(b"%PDF-"):
        return ()
    try:
        doc = _open_pdf_stream(pdf_bytes)
    except Exception:
        return ()
    try:
        lines = _extract_pdf_lines(doc)
    finally:
        doc.close()

    if not lines:
        return ()

    prose_sizes = [line.font_size for line in lines if len(line.text) >= 35 and line.font_size > 0]
    all_sizes = [line.font_size for line in lines if line.font_size > 0]
    body_font_size = (
        float(statistics.median(prose_sizes))
        if prose_sizes
        else (float(statistics.median(all_sizes)) if all_sizes else 0.0)
    )
    normalized_title = collapse_whitespace(paper_title).lower()

    raw_sections: list[tuple[str, list[_PdfLine]]] = []
    preamble_lines: list[_PdfLine] = []
    current_heading: str | None = None
    current_lines: list[_PdfLine] = []
    in_references = False

    for line in lines:
        if _is_pdf_section_heading(
            line,
            body_font_size=body_font_size,
            normalized_title=normalized_title,
        ):
            if current_heading is not None and not in_references:
                raw_sections.append((current_heading, current_lines))
            current_heading = line.text
            current_lines = []
            if _is_reference_list_heading(line.text):
                in_references = True
            continue

        if in_references:
            continue
        if current_heading is None:
            preamble_lines.append(line)
        else:
            current_lines.append(line)

    if current_heading is not None and not in_references:
        raw_sections.append((current_heading, current_lines))

    filtered: list[PaperSection] = []
    for heading, sec_lines in raw_sections:
        if _is_abstract_heading(heading) or _is_backmatter_section(heading):
            continue
        content = _join_pdf_lines_into_paragraphs(sec_lines)
        if not content:
            continue
        filtered.append(
            PaperSection(
                section_id=f"s{len(filtered) + 1}",
                heading=heading,
                content=content,
            )
        )

    if not filtered and preamble_lines and not in_references:
        fallback_lines = [
            line
            for line in preamble_lines
            if not (normalized_title and line.text.lower() == normalized_title)
        ]
        fallback_content = _join_pdf_lines_into_paragraphs(fallback_lines)
        if fallback_content:
            return (
                PaperSection(
                    section_id="s1",
                    heading="Main Text",
                    content=fallback_content,
                ),
            )

    return tuple(filtered)


def _tier1_candidate_urls(paper: Paper) -> list[str]:
    urls: list[str] = []

    def _add(candidate: str | None) -> None:
        if candidate and candidate not in urls:
            urls.append(candidate)

    _add(paper.structured_url)
    if paper.arxiv_id:
        _add(f"https://arxiv.org/html/{paper.arxiv_id}")
    for source_url in (paper.open_access_url, paper.canonical_url):
        if not source_url:
            continue
        match = _PMCID_RE.search(source_url)
        if match is not None:
            pmcid = match.group(1).upper()
            _add(f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML")
    if paper.open_access_url and (
        "/html/" in paper.open_access_url.lower()
        or paper.open_access_url.lower().endswith((".xml", "/fulltextxml"))
    ):
        _add(paper.open_access_url)
    return urls


def _tier2_candidate_pdf_urls(paper: Paper, *, tried_urls: set[str]) -> list[str]:
    urls: list[str] = []

    def _add(candidate: str | None) -> None:
        if candidate and candidate not in tried_urls and candidate not in urls:
            urls.append(candidate)

    _add(paper.open_access_url)
    if paper.arxiv_id:
        _add(f"https://arxiv.org/pdf/{paper.arxiv_id}")
    return urls


def resolve_paper_full_text(
    *,
    client: httpx.Client,
    paper: Paper,
    pdf_cache: PdfCache | None = None,
    now: datetime | None = None,
    persist_pdf: bool = True,
) -> ExtractedFullText | None:
    """Resolve full text via the 3-tier cascade: HTML/JATS XML -> OA PDF -> None (Abstract Only)."""
    tried_urls: set[str] = set()

    # Tier 1: Structured semantic HTML or JATS XML
    for url in _tier1_candidate_urls(paper):
        tried_urls.add(url)
        try:
            response = client.get(url, follow_redirects=True)
        except httpx.HTTPError:
            continue
        if response.status_code >= 400:
            continue
        if response.content.lstrip().startswith(b"%PDF-"):
            pdf_sections = parse_pdf_sections(response.content, paper_title=paper.title)
            if pdf_sections:
                cached_path = (
                    pdf_cache.store(paper.paper_id, response.content, now=now)
                    if persist_pdf and pdf_cache is not None and now is not None
                    else None
                )
                return ExtractedFullText(
                    source_kind="pdf",
                    source_url=url,
                    sections=pdf_sections,
                    cached_pdf_path=cached_path,
                )
            continue

        body = response.text
        if _is_gated_response(response, body_text=body):
            continue

        content_type = response.headers.get("content-type", "").lower()
        stripped = body.lstrip()
        looks_like_xml = (
            "xml" in content_type
            or url.lower().endswith((".xml", "/fulltextxml"))
            or stripped.startswith("<?xml")
            or stripped.startswith("<article")
        ) and not stripped.lower().startswith("<!doctype html")

        if looks_like_xml:
            jats_sections = parse_jats_xml_sections(body)
            if jats_sections:
                return ExtractedFullText(
                    source_kind="jats_xml",
                    source_url=url,
                    sections=jats_sections,
                )
        else:
            html_sections = parse_semantic_html_sections(body)
            if html_sections:
                return ExtractedFullText(
                    source_kind="html",
                    source_url=url,
                    sections=html_sections,
                )

    # Tier 2: Open-access PDF download to local cache + pymupdf heuristic extraction
    for pdf_url in _tier2_candidate_pdf_urls(paper, tried_urls=tried_urls):
        tried_urls.add(pdf_url)
        try:
            response = client.get(pdf_url, follow_redirects=True)
        except httpx.HTTPError:
            continue
        if response.status_code >= 400 or _is_gated_response(response):
            continue
        pdf_bytes = response.content
        if not pdf_bytes.lstrip().startswith(b"%PDF-"):
            continue
        pdf_sections = parse_pdf_sections(pdf_bytes, paper_title=paper.title)
        if not pdf_sections:
            continue
        cached_path = (
            pdf_cache.store(paper.paper_id, pdf_bytes, now=now)
            if persist_pdf and pdf_cache is not None and now is not None
            else None
        )
        return ExtractedFullText(
            source_kind="pdf",
            source_url=pdf_url,
            sections=pdf_sections,
            cached_pdf_path=cached_path,
        )

    # Tier 3: Graceful degradation to Abstract Only
    return None
