"""Bounded pydantic-ai Triage and isolated single-Paper Summarizer stages."""

from __future__ import annotations

import json
from collections.abc import Sequence

from pydantic_ai import Agent
from pydantic_ai.models import Model

from daily_reading_list.domain import (
    Paper,
    PaperSynthesis,
    PaperTriageAssessment,
    Topic,
    TriageBatchOutput,
)

TRIAGE_INSTRUCTIONS = (
    "You perform Triage for a daily research literature Digest. "
    "Score each candidate Paper from 1 to 10 against the reader's Topic natural-language intents, "
    "assign the single best matched_topic from the Paper's candidate_topics, "
    "and provide a concise one-line rationale."
)

SUMMARIZER_INSTRUCTIONS = (
    "You synthesize a single selected scholarly Paper into a concise Brief (2-3 sentence takeaway hook) "
    "and an in-depth structured Extended Summary. Only the public abstract is provided for this Paper "
    "(Abstract Only synthesis), so limitations_and_caveats must explicitly note that findings are synthesized "
    "from the abstract alone without full-text inspection."
)


def run_triage_batches(
    *,
    model: Model,
    topics: Sequence[Topic],
    candidates: Sequence[Paper],
    batch_size: int,
) -> dict[str, PaperTriageAssessment]:
    """Score unseen candidate Papers in bounded batches against Topic intents."""
    if not candidates:
        return {}

    agent = Agent(
        model,
        output_type=TriageBatchOutput,
        instructions=TRIAGE_INSTRUCTIONS,
    )
    topics_by_name = {topic.name: topic for topic in topics}
    assessments_by_id: dict[str, PaperTriageAssessment] = {}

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
        result = agent.run_sync(prompt)
        for assessment in result.output.assessments:
            candidate = batch_by_id.get(assessment.paper_id)
            if candidate is None:
                continue
            if assessment.matched_topic not in candidate.candidate_topics:
                continue
            assessments_by_id[assessment.paper_id] = assessment

    return assessments_by_id


def summarize_paper_abstract(
    *,
    model: Model,
    paper: Paper,
    matched_topic: Topic,
) -> PaperSynthesis:
    """Run an isolated single-Paper pydantic-ai Summarizer invocation on an abstract."""
    agent = Agent(
        model,
        output_type=PaperSynthesis,
        instructions=SUMMARIZER_INSTRUCTIONS,
    )
    prompt = json.dumps(
        {
            "synthesis_basis": "Abstract Only",
            "matched_topic": matched_topic.to_prompt_dict(),
            "paper": paper.to_summary_prompt_dict(),
        },
        indent=2,
    )
    result = agent.run_sync(prompt)
    synthesis = result.output
    caveats = synthesis.extended_summary.limitations_and_caveats.strip()
    if "abstract" not in caveats.lower():
        caveats = f"{caveats} (Synthesized from Abstract Only; full text was not inspected.)"
        synthesis = synthesis.model_copy(
            update={
                "extended_summary": synthesis.extended_summary.model_copy(
                    update={"limitations_and_caveats": caveats}
                )
            }
        )
    return synthesis
