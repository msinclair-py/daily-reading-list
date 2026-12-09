"""Bounded pydantic-ai Triage and isolated single-Paper Summarizer stages."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass

from pydantic_ai import Agent, ModelRetry, RunContext
from pydantic_ai.models import Model

from daily_reading_list.arxiv import normalize_arxiv_base_id
from daily_reading_list.config import ModelProfile
from daily_reading_list.domain import (
    ABSTRACT_ONLY_BASIS,
    Paper,
    PaperSynthesis,
    PaperTriageAssessment,
    Topic,
    TriageBatchOutput,
    paper_rank_key,
)

TRIAGE_INSTRUCTIONS = (
    "You perform Triage for a daily research literature Digest. "
    "Score every candidate Paper in candidate_papers from 1 to 10 against the reader's Topic "
    "natural-language intents, assign the single best matched_topic from each Paper's "
    "candidate_topics, and provide a concise one-line rationale."
)

SUMMARIZER_INSTRUCTIONS = (
    "You synthesize a single selected scholarly Paper into a concise Brief (2-3 sentence takeaway hook) "
    "and an in-depth structured Extended Summary. Only the public abstract is provided for this Paper "
    "(Abstract Only synthesis), so limitations_and_caveats must explicitly note that findings are synthesized "
    "from the abstract alone without full-text inspection."
)


@dataclass(frozen=True)
class SelectedPaper:
    """A Paper scored and selected by Triage for in-depth summarization."""

    paper: Paper
    assessment: PaperTriageAssessment
    matched_topic: Topic

    def rank_key(self) -> tuple[int, int, str]:
        return paper_rank_key(
            relevance_score=self.assessment.relevance_score,
            published_date=self.paper.published_date,
            paper_id=self.paper.paper_id,
        )


def triage_papers(
    *,
    model: Model,
    profile: ModelProfile | None = None,
    topics: Sequence[Topic],
    candidates: Sequence[Paper],
    batch_size: int,
    min_relevance_score: int,
    limit: int,
) -> tuple[list[str], list[SelectedPaper]]:
    """Score unseen candidate Papers in bounded batches and select top Papers up to limit."""
    if not candidates or limit <= 0:
        return [], []

    topics_by_name = {topic.name: topic for topic in topics}
    assessments_by_id: dict[str, PaperTriageAssessment] = {}
    output_spec = (
        profile.resolve_output_type(TriageBatchOutput)
        if profile is not None
        else TriageBatchOutput
    )

    agent: Agent[dict[str, Paper], TriageBatchOutput] = Agent(
        model,
        output_type=output_spec,
        deps_type=dict,
        instructions=TRIAGE_INSTRUCTIONS,
    )

    @agent.output_validator
    def _validate_triage_batch(
        ctx: RunContext[dict[str, Paper]],
        output: TriageBatchOutput,
    ) -> TriageBatchOutput:
        normalized_assessments: list[PaperTriageAssessment] = []
        seen_ids: set[str] = set()
        for item in output.assessments:
            normalized_id = normalize_arxiv_base_id(item.paper_id)
            candidate = ctx.deps.get(normalized_id)
            if candidate is None:
                msg = (
                    f"Unknown paper_id '{item.paper_id}'; expected one of {list(ctx.deps.keys())}."
                )
                raise ModelRetry(msg)
            if item.matched_topic not in candidate.candidate_topics:
                msg = (
                    f"Paper '{normalized_id}' matched_topic '{item.matched_topic}' "
                    f"must be one of its eligible candidate_topics: {candidate.candidate_topics}."
                )
                raise ModelRetry(msg)
            seen_ids.add(normalized_id)
            normalized_assessments.append(
                item
                if item.paper_id == normalized_id
                else item.model_copy(update={"paper_id": normalized_id})
            )

        missing_ids = [pid for pid in ctx.deps if pid not in seen_ids]
        if missing_ids:
            msg = f"Missing Triage assessments for candidate paper_ids: {missing_ids}."
            raise ModelRetry(msg)
        return TriageBatchOutput(assessments=normalized_assessments)

    for start in range(0, len(candidates), batch_size):
        batch = candidates[start : start + batch_size]
        batch_by_id = {paper.paper_id: paper for paper in batch}
        eligible_topic_names = {
            topic_name
            for paper in batch
            for topic_name in paper.candidate_topics
            if topic_name in topics_by_name
        }
        batch_topics_payload = [
            topics_by_name[name].to_prompt_dict()
            for name in topics_by_name
            if name in eligible_topic_names
        ]
        prompt = json.dumps(
            {
                "topics": batch_topics_payload,
                "candidate_papers": [paper.to_triage_prompt_dict() for paper in batch],
            },
            indent=2,
        )
        result = agent.run_sync(prompt, deps=batch_by_id)
        for assessment in result.output.assessments:
            assessments_by_id[assessment.paper_id] = assessment

    scored_ids = [paper.paper_id for paper in candidates if paper.paper_id in assessments_by_id]
    qualified: list[SelectedPaper] = []
    for paper in candidates:
        paper_assessment = assessments_by_id.get(paper.paper_id)
        if paper_assessment is None or paper_assessment.relevance_score < min_relevance_score:
            continue
        matched_topic = topics_by_name.get(paper_assessment.matched_topic)
        if matched_topic is None:
            continue
        qualified.append(
            SelectedPaper(
                paper=paper,
                assessment=paper_assessment,
                matched_topic=matched_topic,
            )
        )

    qualified.sort(key=SelectedPaper.rank_key)
    return scored_ids, qualified[:limit]


def summarize_paper_abstract(
    *,
    model: Model,
    profile: ModelProfile | None = None,
    paper: Paper,
    matched_topic: Topic,
) -> PaperSynthesis:
    """Run an isolated single-Paper pydantic-ai Summarizer invocation on an abstract."""
    output_spec = (
        profile.resolve_output_type(PaperSynthesis) if profile is not None else PaperSynthesis
    )
    agent: Agent[None, PaperSynthesis] = Agent(
        model,
        output_type=output_spec,
        instructions=SUMMARIZER_INSTRUCTIONS,
    )
    prompt = json.dumps(
        {
            "synthesis_basis": ABSTRACT_ONLY_BASIS,
            "matched_topic": matched_topic.to_prompt_dict(),
            "paper": paper.to_summary_prompt_dict(),
        },
        indent=2,
    )
    result = agent.run_sync(prompt)
    return result.output.with_abstract_only_caveat()
