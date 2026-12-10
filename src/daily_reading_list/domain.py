"""Domain concepts aligned with GLOSSARY.md."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Final, Literal

from pydantic import BaseModel, ConfigDict, Field

ABSTRACT_ONLY_BASIS: Final[Literal["Abstract Only"]] = "Abstract Only"
SynthesisBasis = Literal["Abstract Only"]


@dataclass(frozen=True)
class DateWindow:
    """UTC publication lookback interval queried against scholarly Sources."""

    start: datetime
    end: datetime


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

    model_config = ConfigDict(frozen=True)

    name: str = Field(min_length=1)
    intent: str = Field(min_length=1)
    keywords: list[str] = Field(min_length=1)
    exclude_keywords: list[str] = Field(default_factory=list)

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

    def with_additional_topic(self, topic_name: str) -> Paper:
        if topic_name in self.candidate_topics:
            return self
        return self.model_copy(update={"candidate_topics": [*self.candidate_topics, topic_name]})

    def to_triage_prompt_dict(self) -> dict[str, Any]:
        return self.model_dump(
            mode="json",
            exclude={"canonical_url", "open_access_url"},
            exclude_none=True,
        )

    def to_summary_prompt_dict(self) -> dict[str, Any]:
        return self.model_dump(
            mode="json",
            exclude={"candidate_topics"},
            exclude_none=True,
        )


class PaperTriageAssessment(BaseModel):
    """Relevance assessment for a single candidate Paper during Triage."""

    model_config = ConfigDict(frozen=True)

    paper_id: str
    relevance_score: int = Field(ge=1, le=10)
    matched_topic: str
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
    matched_topic: str
    relevance_score: int = Field(ge=1, le=10)
    triage_rationale: str
    synthesis_basis: SynthesisBasis = ABSTRACT_ONLY_BASIS
    brief: Brief
    extended_summary: ExtendedSummary

    @classmethod
    def from_synthesis(
        cls,
        *,
        paper: Paper,
        assessment: PaperTriageAssessment,
        synthesis: PaperSynthesis,
    ) -> DigestPaper:
        return cls(
            paper=paper,
            matched_topic=assessment.matched_topic,
            relevance_score=assessment.relevance_score,
            triage_rationale=assessment.rationale,
            synthesis_basis=ABSTRACT_ONLY_BASIS,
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
