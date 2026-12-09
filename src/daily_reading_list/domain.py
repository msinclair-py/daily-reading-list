"""Domain concepts aligned with GLOSSARY.md."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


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

    name: str = Field(min_length=1)
    intent: str = Field(min_length=1)
    keywords: list[str] = Field(min_length=1)
    exclude_keywords: list[str] = Field(default_factory=list)

    def to_prompt_dict(self) -> dict[str, str]:
        return {"name": self.name, "intent": self.intent}


class Paper(BaseModel):
    """A distinct scholarly work discovered from a Source."""

    paper_id: str
    title: str
    authors: list[str]
    published_date: date
    source: str
    abstract: str
    canonical_url: str
    candidate_topics: list[str]

    def to_triage_prompt_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json", exclude={"canonical_url"})

    def to_summary_prompt_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json", exclude={"candidate_topics"})


class PaperTriageAssessment(BaseModel):
    """Relevance assessment for a single candidate Paper during Triage."""

    paper_id: str
    relevance_score: int = Field(ge=1, le=10)
    matched_topic: str
    rationale: str


class TriageBatchOutput(BaseModel):
    """Structured output returned by a batched Triage agent call."""

    assessments: list[PaperTriageAssessment]


class Brief(BaseModel):
    """Concise top-level summary of a Paper shown on a Digest splash view."""

    takeaway: str = Field(min_length=1)


class ExtendedSummary(BaseModel):
    """In-depth structured synthesis of a Paper revealed when expanding a Brief."""

    problem_and_motivation: str = Field(min_length=1)
    methodology_and_approach: str = Field(min_length=1)
    key_findings: str = Field(min_length=1)
    limitations_and_caveats: str = Field(min_length=1)
    topic_relevance: str = Field(min_length=1)


class PaperSynthesis(BaseModel):
    """Combined Brief and Extended Summary returned by an isolated single-Paper Summarizer run."""

    brief: Brief
    extended_summary: ExtendedSummary


class DigestPaper(BaseModel):
    """A Paper selected by Triage and synthesized for inclusion in a Digest."""

    paper: Paper
    matched_topic: str
    relevance_score: int = Field(ge=1, le=10)
    triage_rationale: str
    synthesis_basis: Literal["Abstract Only"] = "Abstract Only"
    brief: Brief
    extended_summary: ExtendedSummary

    def rank_key(self) -> tuple[int, int, str]:
        return paper_rank_key(
            relevance_score=self.relevance_score,
            published_date=self.paper.published_date,
            paper_id=self.paper.paper_id,
        )


class Digest(BaseModel):
    """An immutable, dated daily edition of curated Papers selected and summarized for the reader."""

    digest_date: date
    generated_at: datetime
    papers: list[DigestPaper]
