"""Domain concepts aligned with GLOSSARY.md."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime
import re
from typing import Any, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

ABSTRACT_ONLY_BASIS: Final[Literal["Abstract Only"]] = "Abstract Only"
FULL_TEXT_BASIS: Final[Literal["Full Text"]] = "Full Text"
SynthesisBasis = Literal["Full Text", "Abstract Only"]
_PMCID_RE = re.compile(r"\b(PMC\d+)\b", flags=re.IGNORECASE)
_STRUCTURED_XML_SUFFIXES = (".xml", "/fulltextxml")


def is_structured_xml_url(url: str) -> bool:
    return url.lower().endswith(_STRUCTURED_XML_SUFFIXES)


def _deduplicated_urls(candidates: list[str | None]) -> list[str]:
    urls: list[str] = []
    for candidate in candidates:
        if candidate and candidate not in urls:
            urls.append(candidate)
    return urls


def arxiv_html_url(arxiv_id: str) -> str:
    return f"https://arxiv.org/html/{arxiv_id}"


def arxiv_pdf_url(arxiv_id: str) -> str:
    return f"https://arxiv.org/pdf/{arxiv_id}"


def europe_pmc_full_text_xml_url(identifier: str) -> str:
    return f"https://www.ebi.ac.uk/europepmc/webservices/rest/{identifier}/fullTextXML"


@dataclass(frozen=True)
class DateWindow:
    """UTC publication lookback interval queried against scholarly Sources."""

    start: datetime
    end: datetime

    def utc_date_bounds(self) -> tuple[date, date]:
        return (self.start.astimezone(UTC).date(), self.end.astimezone(UTC).date())

    def contains_date(self, candidate_date: date) -> bool:
        start_date, end_date = self.utc_date_bounds()
        return start_date <= candidate_date <= end_date

    def contains_datetime(self, moment: datetime) -> bool:
        utc_moment = moment.astimezone(UTC)
        return self.start.astimezone(UTC) <= utc_moment <= self.end.astimezone(UTC)


def paper_rank_key(
    *,
    relevance_score: int,
    published_date: date,
    paper_id: str,
) -> tuple[int, int, str]:
    """Canonical ordering key for Papers within a Digest (highest score, newest date, stable ID)."""
    return (-relevance_score, -published_date.toordinal(), paper_id)


class Topic(BaseModel):
    """A named research interest pairing search keywords/exclusions with natural-language intent."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1)
    intent: str = Field(min_length=1)
    keywords: list[str] = Field(min_length=1)
    exclude_keywords: list[str] = Field(default_factory=list)
    max_papers: int | None = Field(default=None, ge=1)

    @property
    def has_exclusions(self) -> bool:
        return any(kw.strip() for kw in self.exclude_keywords)

    def matches_text(self, text: str) -> bool:
        lowered = text.lower()
        return any(kw.strip().lower() in lowered for kw in self.keywords if kw.strip())

    def excludes_text(self, text: str) -> bool:
        lowered = text.lower()
        return any(kw.strip().lower() in lowered for kw in self.exclude_keywords if kw.strip())

    def to_prompt_dict(self) -> dict[str, str]:
        return {"name": self.name, "intent": self.intent}


class Paper(BaseModel):
    """A distinct scholarly work discovered from a Source."""

    model_config = ConfigDict(frozen=True)

    paper_id: str
    title: str
    authors: list[str]
    published_date: date
    source: str
    abstract: str
    canonical_url: str
    candidate_topics: list[str]
    doi: str | None = None
    arxiv_id: str | None = None
    open_access_url: str | None = None
    structured_url: str | None = None

    def with_additional_topic(self, topic_name: str) -> Paper:
        if topic_name in self.candidate_topics:
            return self
        return self.model_copy(update={"candidate_topics": [*self.candidate_topics, topic_name]})

    def merge_duplicate(self, incoming: Paper, *, preferred_doi: str | None) -> Paper:
        merged_topics = list(self.candidate_topics)
        for topic_name in incoming.candidate_topics:
            if topic_name not in merged_topics:
                merged_topics.append(topic_name)
        return self.model_copy(
            update={
                "candidate_topics": merged_topics,
                "doi": preferred_doi,
                "arxiv_id": self.arxiv_id or incoming.arxiv_id,
                "open_access_url": self.open_access_url or incoming.open_access_url,
                "structured_url": self.structured_url or incoming.structured_url,
                "authors": self.authors if self.authors else incoming.authors,
            }
        )

    def to_triage_prompt_dict(self) -> dict[str, Any]:
        return self.model_dump(
            mode="json",
            exclude={"canonical_url", "open_access_url", "structured_url"},
            exclude_none=True,
        )

    def to_summary_prompt_dict(self) -> dict[str, Any]:
        return self.model_dump(
            mode="json",
            exclude={"candidate_topics", "structured_url"},
            exclude_none=True,
        )

    @property
    def distinct_open_access_url(self) -> str | None:
        if self.open_access_url and self.open_access_url != self.canonical_url:
            return self.open_access_url
        if self.arxiv_id:
            fallback_pdf = arxiv_pdf_url(self.arxiv_id)
            if fallback_pdf != self.canonical_url:
                return fallback_pdf
        return None

    def structured_full_text_urls(self) -> list[str]:
        pmc_candidates: list[str | None] = []
        for source_url in (self.open_access_url, self.canonical_url):
            if source_url:
                match = _PMCID_RE.search(source_url)
                if match is not None:
                    pmc_candidates.append(europe_pmc_full_text_xml_url(match.group(1).upper()))
        oa_structured = (
            self.open_access_url
            if self.open_access_url
            and (
                "/html/" in self.open_access_url.lower()
                or is_structured_xml_url(self.open_access_url)
            )
            else None
        )
        return _deduplicated_urls(
            [
                self.structured_url,
                arxiv_html_url(self.arxiv_id) if self.arxiv_id else None,
                *pmc_candidates,
                oa_structured,
            ]
        )

    def open_access_pdf_urls(self) -> list[str]:
        return _deduplicated_urls(
            [
                self.open_access_url,
                arxiv_pdf_url(self.arxiv_id) if self.arxiv_id else None,
            ]
        )


class PaperTriageAssessment(BaseModel):
    """Relevance assessment for a single candidate Paper during Triage."""

    model_config = ConfigDict(frozen=True)

    paper_id: str
    relevance_score: int = Field(ge=1, le=10)
    matched_topics: list[str] = Field(default_factory=list)
    rationale: str


class TriageBatchOutput(BaseModel):
    """Structured output returned by a batched Triage agent call."""

    model_config = ConfigDict(frozen=True)

    assessments: list[PaperTriageAssessment]


class Brief(BaseModel):
    """Concise top-level summary of a Paper shown on a Digest splash view."""

    model_config = ConfigDict(frozen=True)

    takeaway: str = Field(min_length=1)


class ExtendedSummary(BaseModel):
    """In-depth structured synthesis of a Paper revealed when expanding a Brief."""

    model_config = ConfigDict(frozen=True)

    problem_and_motivation: str = Field(min_length=1)
    methodology_and_approach: str = Field(min_length=1)
    key_findings: str = Field(min_length=1)
    limitations_and_caveats: str = Field(min_length=1)
    topic_relevance: str = Field(min_length=1)


class PaperSynthesis(BaseModel):
    """Combined Brief and Extended Summary returned by an isolated single-Paper Summarizer run."""

    model_config = ConfigDict(frozen=True)

    brief: Brief
    extended_summary: ExtendedSummary

    def with_abstract_only_caveat(self) -> PaperSynthesis:
        caveats = self.extended_summary.limitations_and_caveats.strip()
        if "abstract" in caveats.lower():
            return self
        updated_caveats = (
            f"{caveats} (Synthesized from {ABSTRACT_ONLY_BASIS}; full text was not inspected.)"
        )
        return self.model_copy(
            update={
                "extended_summary": self.extended_summary.model_copy(
                    update={"limitations_and_caveats": updated_caveats}
                )
            }
        )


class DigestPaper(BaseModel):
    """A Paper selected by Triage and synthesized for inclusion in a Digest."""

    model_config = ConfigDict(frozen=True)

    paper: Paper
    matched_topics: list[str] = Field(min_length=1)
    relevance_score: int = Field(ge=1, le=10)
    triage_rationale: str
    synthesis_basis: SynthesisBasis = ABSTRACT_ONLY_BASIS
    brief: Brief
    extended_summary: ExtendedSummary

    @model_validator(mode="before")
    @classmethod
    def _upgrade_legacy_matched_topic(cls, data: Any) -> Any:
        if isinstance(data, dict) and "matched_topics" not in data and "matched_topic" in data:
            legacy = data["matched_topic"]
            copied = {k: v for k, v in data.items() if k != "matched_topic"}
            copied["matched_topics"] = [legacy] if isinstance(legacy, str) and legacy else []
            return copied
        return data

    @classmethod
    def from_synthesis(
        cls,
        *,
        paper: Paper,
        assessment: PaperTriageAssessment,
        synthesis: PaperSynthesis,
        synthesis_basis: SynthesisBasis = ABSTRACT_ONLY_BASIS,
    ) -> DigestPaper:
        return cls(
            paper=paper,
            matched_topics=list(assessment.matched_topics),
            relevance_score=assessment.relevance_score,
            triage_rationale=assessment.rationale,
            synthesis_basis=synthesis_basis,
            brief=synthesis.brief,
            extended_summary=synthesis.extended_summary,
        )

    def rank_key(self) -> tuple[int, int, str]:
        return paper_rank_key(
            relevance_score=self.relevance_score,
            published_date=self.paper.published_date,
            paper_id=self.paper.paper_id,
        )


class Digest(BaseModel):
    """An immutable, dated daily edition of curated Papers selected and summarized for the reader."""

    model_config = ConfigDict(frozen=True)

    digest_date: date
    generated_at: datetime
    papers: list[DigestPaper]
