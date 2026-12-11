"""Parsers extracting cleaned Paper sections from JATS XML, semantic HTML, and PDFs."""

from __future__ import annotations

import re
import statistics
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from html.parser import HTMLParser
from typing import Any, Literal, TypedDict

import pymupdf

from daily_reading_list.sources._common import collapse_whitespace

_HEADING_PREFIX_RE = re.compile(
    r"^(?:(?i:section)\s+[A-Za-z0-9.]+(?:[.):\s-]+)|"
    r"[0-9]+(?:\.[0-9]+)*(?:[.):\s-]+)|"
    r"[IVXLCDM]+[.):](?:[\s-]+)?|"
    r"[A-Z][.):](?:[\s-]+)?)\s*"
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
_REFERENCE_TITLES = frozenset(
    {
        "bibliography",
        "literature cited",
        "reference",
        "references",
        "references and notes",
        "works cited",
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
_HTML_VOID_TAGS = frozenset(
    {
        "area",
        "base",
        "br",
        "col",
        "embed",
        "hr",
        "img",
        "input",
        "link",
        "meta",
        "param",
        "source",
        "track",
        "wbr",
    }
)


class SectionPayload(TypedDict):
    section_id: str
    heading: str
    content: str


@dataclass(frozen=True)
class PaperSection:
    """A named, cleaned logical section extracted from a Paper's full text."""

    section_id: str
    heading: str
    content: str

    @property
    def char_count(self) -> int:
        return len(self.content)

    def to_prompt_dict(self) -> SectionPayload:
        return SectionPayload(
            section_id=self.section_id,
            heading=self.heading,
            content=self.content,
        )


def normalize_heading_title(heading: str) -> str:
    collapsed = collapse_whitespace(heading).strip(" .:-")
    stripped = _HEADING_PREFIX_RE.sub("", collapsed).strip(" .:-").lower()
    return stripped or collapsed.lower()


def _local_tag(tag: str) -> str:
    if "}" in tag:
        return tag.split("}", maxsplit=1)[1]
    return tag


def _is_backmatter_section(heading: str, *, sec_type: str = "") -> bool:
    if sec_type.strip().lower() in _BACKMATTER_SEC_TYPES:
        return True
    return normalize_heading_title(heading) in _BACKMATTER_TITLES


def _is_reference_list_heading(heading: str) -> bool:
    return normalize_heading_title(heading) in _REFERENCE_TITLES


def _is_abstract_heading(heading: str) -> bool:
    return normalize_heading_title(heading) == "abstract"


def _number_filtered_sections(raw_sections: list[tuple[str, str]]) -> tuple[PaperSection, ...]:
    filtered: list[PaperSection] = []
    for heading, content in raw_sections:
        cleaned = content.strip()
        if not cleaned or _is_abstract_heading(heading) or _is_backmatter_section(heading):
            continue
        filtered.append(
            PaperSection(
                section_id=f"s{len(filtered) + 1}",
                heading=heading,
                content=cleaned,
            )
        )
    return tuple(filtered)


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

    return _number_filtered_sections(raw_sections)


@dataclass(frozen=True)
class _HtmlEvent:
    kind: Literal["heading", "para"]
    tag: str
    text: str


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
        self.events: list[_HtmlEvent] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        lower = tag.lower()
        if self._ignore_stack:
            if lower not in _HTML_VOID_TAGS:
                self._ignore_stack.append(lower)
            return

        attr_map = dict(attrs)
        classes = set((attr_map.get("class") or "").split())
        if lower in self._IGNORED_TAGS or (classes & self._IGNORED_CLASSES):
            if lower not in _HTML_VOID_TAGS:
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
            for idx in range(len(self._ignore_stack) - 1, -1, -1):
                if self._ignore_stack[idx] == lower:
                    del self._ignore_stack[idx:]
                    break
            return

        if lower == self._active_heading_tag:
            heading_text = collapse_whitespace("".join(self._heading_parts))
            if heading_text:
                self.events.append(_HtmlEvent(kind="heading", tag=lower, text=heading_text))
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
            self.events.append(_HtmlEvent(kind="para", tag=self._active_para_tag, text=para_text))
        self._active_para_tag = None
        self._para_parts = []


def parse_semantic_html_sections(html_text: str) -> tuple[PaperSection, ...]:
    """Parse structured semantic HTML (such as arXiv LaTeXML) into named sections."""
    parser = _SemanticHtmlSectionParser()
    parser.feed(html_text)
    parser.close()

    heading_levels = {ev.tag for ev in parser.events if ev.kind == "heading"}
    if not parser.saw_semantic_container or not heading_levels:
        return ()
    top_level = "h2" if "h2" in heading_levels else ("h3" if "h3" in heading_levels else "h4")

    sections: list[tuple[str, list[str]]] = []
    current_heading: str | None = None
    current_paragraphs: list[str] = []
    pending_subheading: str | None = None
    in_backmatter_subheading = False

    for ev in parser.events:
        if ev.kind == "heading":
            if ev.tag == top_level:
                if current_heading is not None and current_paragraphs:
                    sections.append((current_heading, current_paragraphs))
                current_heading = ev.text
                current_paragraphs = []
                pending_subheading = None
                in_backmatter_subheading = False
            elif current_heading is not None:
                in_backmatter_subheading = _is_backmatter_section(ev.text)
                pending_subheading = None if in_backmatter_subheading else ev.text
        elif ev.kind == "para" and current_heading is not None:
            if in_backmatter_subheading:
                continue
            if pending_subheading is not None:
                current_paragraphs.append(f"{pending_subheading}\n{ev.text}")
                pending_subheading = None
            else:
                current_paragraphs.append(ev.text)

    if current_heading is not None and current_paragraphs:
        sections.append((current_heading, current_paragraphs))

    return _number_filtered_sections(
        [(heading, "\n\n".join(paragraphs)) for heading, paragraphs in sections]
    )


@dataclass(frozen=True)
class _PdfLine:
    page_index: int
    top: float
    bottom: float
    font_size: float
    text: str


def _open_pdf_stream(pdf_bytes: bytes) -> Any:
    loader: Any = pymupdf
    return loader.open(stream=pdf_bytes, filetype="pdf")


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
    if not text or len(text) > 95 or text[0].islower() or text.endswith("."):
        return False
    lowered = text.lower()
    if line.page_index == 0 and normalized_title and (
        lowered in normalized_title or normalized_title in lowered
    ):
        return False

    normalized_heading = normalize_heading_title(text)
    if normalized_heading in _CANONICAL_BODY_HEADINGS or normalized_heading in _BACKMATTER_TITLES:
        return True

    if _NUMBERED_HEADING_RE.fullmatch(text):
        return True

    return (
        body_font_size > 0.0
        and line.font_size >= body_font_size + 1.2
        and len(text.split()) <= 12
        and (text[0].isupper() or text[0].isdigit())
    )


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
            if (
                current_parts[-1].endswith("-")
                and len(current_parts[-1]) > 1
                and line.text[:1].islower()
            ):
                current_parts[-1] = current_parts[-1][:-1] + line.text
            else:
                current_parts.append(line.text)
        prev = line
    if current_parts:
        paragraphs.append(collapse_whitespace(" ".join(current_parts)))
    return "\n\n".join(p for p in paragraphs if p)


def parse_pdf_sections(pdf_bytes: bytes, *, paper_title: str = "") -> tuple[PaperSection, ...]:
    """Extract heuristic sections via pymupdf and strip trailing References/Acknowledgments."""
    if not pdf_bytes.lstrip().startswith(b"%PDF-"):
        return ()
    try:
        doc = _open_pdf_stream(pdf_bytes)
    except (RuntimeError, ValueError, TypeError, OSError):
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

    filtered = _number_filtered_sections(
        [
            (heading, _join_pdf_lines_into_paragraphs(sec_lines))
            for heading, sec_lines in raw_sections
        ]
    )

    if not filtered and preamble_lines:
        fallback_lines = [
            line
            for line in preamble_lines
            if not (
                normalized_title
                and (
                    line.text.lower() in normalized_title
                    or normalized_title in line.text.lower()
                )
            )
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

    return filtered
