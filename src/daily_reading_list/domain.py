"""Domain concepts aligned with GLOSSARY.md."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Any, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

ABSTRACT_ONLY_BASIS: Final = "Abstract Only"
FULL_TEXT_BASIS: Final = "Full Text"
MIN_PERSONAL_DIGEST_PAPERS: Final = 1
DEFAULT_PERSONAL_DIGEST_PAPERS: Final = 3
MAX_PERSONAL_DIGEST_PAPERS: Final = 6
SynthesisBasis = Literal["Full Text", "Abstract Only"]
LayoutPreference = Literal["workbench", "field_grid"]
ProfileRole = Literal["reader", "admin"]
ProfileStatus = Literal["active", "disabled"]
ProfileCurationStatus = Literal["ok", "degraded", "skipped_empty_topics", "config_error", "error"]
FeedbackSentiment = Literal["up", "down"]
OriginDigestKind = Literal["personal", "shared"]


def compute_rubric_score(*, topical_fit: int, quality_and_novelty: int) -> int:
    """Deterministically combine 1..10 rubric sub-scores via equal 50/50 half-up rounding."""
    return (topical_fit + quality_and_novelty + 1) // 2


@dataclass(frozen=True)
class DiagnosticFailureBanner:
    """Active scheduled run diagnostic failure state surfaced to signed-in Profiles (and sanitized to public)."""

    failed_at: datetime
    heading: str
    summary: str
    remediation: str


@dataclass(frozen=True)
class SharedDigestModelSettings:
    """Admin-configured runtime model overrides for the next Shared Digest curation run."""

    triage_model_profile: str | None = None
    summarizer_model_profile: str | None = None
    updated_at: datetime | None = None
    updated_by_handle: str | None = None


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
    publication_type: str | None = None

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
                "publication_type": self.publication_type or incoming.publication_type,
                "authors": self.authors if self.authors else incoming.authors,
            }
        )

    def to_triage_prompt_dict(self) -> dict[str, Any]:
        return self.model_dump(
            mode="json",
            exclude={
                "canonical_url",
                "open_access_url",
                "structured_url",
                "doi",
                "arxiv_id",
            },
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
        return None


class PaperTriageAssessment(BaseModel):
    """Multi-criteria relevance assessment for a single candidate Paper during Pass 1 Triage."""

    model_config = ConfigDict(frozen=True)

    paper_id: str
    topical_fit: int = Field(ge=1, le=10)
    quality_and_novelty: int = Field(ge=1, le=10)
    relevance_score: int = Field(ge=1, le=10)
    matched_topics: list[str] = Field(default_factory=list)
    rationale: str

    @model_validator(mode="before")
    @classmethod
    def _derive_rubric_scores(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        copied = dict(data)
        has_fit = copied.get("topical_fit") is not None
        has_qual = copied.get("quality_and_novelty") is not None
        has_rel = copied.get("relevance_score") is not None
        if has_fit and has_qual:
            try:
                fit_val = int(copied["topical_fit"])
                qual_val = int(copied["quality_and_novelty"])
            except (TypeError, ValueError):
                return copied
            copied["relevance_score"] = compute_rubric_score(
                topical_fit=fit_val,
                quality_and_novelty=qual_val,
            )
        elif has_rel and not has_fit and not has_qual:
            copied["topical_fit"] = copied["relevance_score"]
            copied["quality_and_novelty"] = copied["relevance_score"]
        return copied


class TriageBatchOutput(BaseModel):
    """Structured output returned by a Pass 1 batched Triage agent call."""

    model_config = ConfigDict(frozen=True)

    assessments: list[PaperTriageAssessment]


class TriageRerankEntry(BaseModel):
    """Comparative head-to-head ranking entry for a Pass 2 tournament finalist."""

    model_config = ConfigDict(frozen=True)

    paper_id: str
    rank: int = Field(ge=1)
    topical_fit: int = Field(ge=1, le=10)
    quality_and_novelty: int = Field(ge=1, le=10)
    vetoed: bool = False
    rationale: str

    @property
    def relevance_score(self) -> int:
        return compute_rubric_score(
            topical_fit=self.topical_fit,
            quality_and_novelty=self.quality_and_novelty,
        )


class TriageRerankOutput(BaseModel):
    """Structured output returned by the Pass 2 comparative tournament rerank call."""

    model_config = ConfigDict(frozen=True)

    rankings: list[TriageRerankEntry]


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
    topical_fit: int | None = Field(default=None, ge=1, le=10)
    quality_and_novelty: int | None = Field(default=None, ge=1, le=10)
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
            topical_fit=assessment.topical_fit,
            quality_and_novelty=assessment.quality_and_novelty,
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
    warnings: list[str] = Field(default_factory=list)


class PersonalDigest(BaseModel):
    """A Profile-specific dated Digest of up to 6 Papers not featured in the Shared Digest."""

    model_config = ConfigDict(frozen=True)

    profile_id: str
    digest_date: date
    generated_at: datetime
    papers: list[DigestPaper]
    warnings: list[str] = Field(default_factory=list)
    topics_fingerprint: str
    watermark_at: datetime | None = None


class Profile(BaseModel):
    """An invite-only reader identity pairing credentials with Topics, Feedback, and preferences."""

    model_config = ConfigDict(frozen=True)

    profile_id: str
    handle: str
    display_name: str
    password_hash: str
    role: ProfileRole = "reader"
    status: ProfileStatus = "active"
    default_layout: LayoutPreference = "workbench"
    max_papers: int = Field(
        default=DEFAULT_PERSONAL_DIGEST_PAPERS,
        ge=MIN_PERSONAL_DIGEST_PAPERS,
        le=MAX_PERSONAL_DIGEST_PAPERS,
    )
    triage_model_profile: str | None = None
    summarizer_model_profile: str | None = None
    created_at: datetime
    last_login_at: datetime | None = None
    last_curation_status: ProfileCurationStatus | None = None
    last_curation_error: str | None = None
    last_curated_at: datetime | None = None

    @property
    def is_admin(self) -> bool:
        return self.role == "admin"


class ProfileSession(BaseModel):
    """A revocable browser bearer session authenticated to an active Profile."""

    model_config = ConfigDict(frozen=True)

    session_token_hash: str
    profile_id: str
    csrf_token: str
    created_at: datetime
    expires_at: datetime
    last_seen_at: datetime


class FeedbackPaperSnapshot(BaseModel):
    """Server-resolved Paper metadata persisted with a Profile's Feedback judgment."""

    model_config = ConfigDict(frozen=True)

    paper_id: str
    title: str
    authors: list[str]
    published_date: date
    source: str
    abstract: str
    brief_takeaway: str
    origin_digest_kind: OriginDigestKind
    origin_digest_date: date
    origin_matched_topics: list[str]


class Feedback(BaseModel):
    """A Profile's reversible thumbs-up or thumbs-down judgment on a curated Paper."""

    model_config = ConfigDict(frozen=True)

    profile_id: str
    paper_id: str
    sentiment: FeedbackSentiment
    identity_keys: list[str]
    snapshot: FeedbackPaperSnapshot
    created_at: datetime
    updated_at: datetime
