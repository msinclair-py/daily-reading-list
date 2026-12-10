"""Bounded pydantic-ai Triage and isolated single-Paper Summarizer stages."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass

from pydantic_ai import Agent, ModelRetry, RunContext

from daily_reading_list.sources import normalize_arxiv_base_id
from daily_reading_list.config import ResolvedStageModel
from daily_reading_list.domain import (
    ABSTRACT_ONLY_BASIS,
    DigestPaper,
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
    "natural-language intents, list all genuinely matching Topics in matched_topics from each "
    "Paper's candidate_topics (in descending order of relevance), and provide a concise one-line "
    "rationale."
)

SUMMARIZER_INSTRUCTIONS = (
    "You synthesize a single selected scholarly Paper into a concise Brief (2-3 sentence takeaway hook) "
    "and an in-depth structured Extended Summary addressing relevance across all matched_topics. "
    "Only the public abstract is provided for this Paper (Abstract Only synthesis), so "
    "limitations_and_caveats must explicitly note that findings are synthesized from the abstract "
    "alone without full-text inspection."
)


@dataclass(frozen=True)
class _TriageBatchDeps:
    candidates_by_id: dict[str, Paper]
    min_relevance_score: int


@dataclass(frozen=True)
class SelectedPaper:
    """A Paper scored and selected by Triage for in-depth summarization."""

    paper: Paper
    assessment: PaperTriageAssessment
    matched_topics: tuple[Topic, ...]

    def rank_key(self) -> tuple[int, int, str]:
        return paper_rank_key(
            relevance_score=self.assessment.relevance_score,
            published_date=self.paper.published_date,
            paper_id=self.paper.paper_id,
        )


def triage_papers(
    *,
    stage_model: ResolvedStageModel,
    topics: Sequence[Topic],
    candidates: Sequence[Paper],
    batch_size: int,
    min_relevance_score: int,
    limit: int,
    existing_digest_papers: Sequence[DigestPaper] = (),
) -> tuple[list[str], list[SelectedPaper]]:
    """Score unseen candidate Papers in bounded batches and select top Papers up to limit."""
    if not candidates or limit <= 0:
        return [], []

    topics_by_name = {topic.name: topic for topic in topics}
    assessments_by_id: dict[str, PaperTriageAssessment] = {}

    agent: Agent[_TriageBatchDeps, TriageBatchOutput] = Agent(
        stage_model.model,
        output_type=stage_model.output_type(TriageBatchOutput),
        deps_type=_TriageBatchDeps,
        instructions=TRIAGE_INSTRUCTIONS,
    )

    @agent.output_validator
    def _validate_triage_batch(
        ctx: RunContext[_TriageBatchDeps],
        output: TriageBatchOutput,
    ) -> TriageBatchOutput:
        candidates_by_id = ctx.deps.candidates_by_id
        normalized_assessments: list[PaperTriageAssessment] = []
        seen_ids: set[str] = set()
        for item in output.assessments:
            raw_id = item.paper_id.strip()
            if raw_id in candidates_by_id:
                normalized_id = raw_id
            else:
                normalized_id = normalize_arxiv_base_id(raw_id)
            candidate = candidates_by_id.get(normalized_id)
            if candidate is None:
                msg = (
                    f"Unknown paper_id '{item.paper_id}'; "
                    f"expected one of {list(candidates_by_id.keys())}."
                )
                raise ModelRetry(msg)

            if normalized_id in seen_ids:
                msg = (
                    f"Duplicate Triage assessment for paper_id '{normalized_id}'; "
                    "return a single merged assessment listing all matched_topics."
                )
                raise ModelRetry(msg)

            cleaned_topics = list(
                dict.fromkeys(t.strip() for t in item.matched_topics if t.strip())
            )
            invalid_topics = [
                topic_name
                for topic_name in cleaned_topics
                if topic_name not in candidate.candidate_topics
            ]
            if invalid_topics:
                msg = (
                    f"Paper '{normalized_id}' matched_topics {invalid_topics} "
                    f"must belong to its eligible candidate_topics: {candidate.candidate_topics}."
                )
                raise ModelRetry(msg)
            if item.relevance_score >= ctx.deps.min_relevance_score and not cleaned_topics:
                msg = (
                    f"Paper '{normalized_id}' scored {item.relevance_score} and must specify at "
                    f"least one matched Topic from {candidate.candidate_topics}."
                )
                raise ModelRetry(msg)

            seen_ids.add(normalized_id)
            normalized_assessments.append(
                item.model_copy(
                    update={
                        "paper_id": normalized_id,
                        "matched_topics": cleaned_topics,
                    }
                )
            )

        missing_ids = [pid for pid in candidates_by_id if pid not in seen_ids]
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
        result = agent.run_sync(
            prompt,
            deps=_TriageBatchDeps(
                candidates_by_id=batch_by_id,
                min_relevance_score=min_relevance_score,
            ),
        )
        for assessment in result.output.assessments:
            assessments_by_id[assessment.paper_id] = assessment

    scored_ids = [paper.paper_id for paper in candidates if paper.paper_id in assessments_by_id]
    qualified: list[SelectedPaper] = []
    for paper in candidates:
        paper_assessment = assessments_by_id.get(paper.paper_id)
        if paper_assessment is None or paper_assessment.relevance_score < min_relevance_score:
            continue
        matched_topics = tuple(
            topics_by_name[name]
            for name in paper_assessment.matched_topics
            if name in topics_by_name
        )
        if not matched_topics:
            continue
        qualified.append(
            SelectedPaper(
                paper=paper,
                assessment=paper_assessment,
                matched_topics=matched_topics,
            )
        )

    qualified.sort(key=SelectedPaper.rank_key)
    selected = _select_digest_papers(
        qualified=qualified,
        topics=topics,
        limit=limit,
        existing_digest_papers=existing_digest_papers,
    )
    return scored_ids, selected


def _select_digest_papers(
    *,
    qualified: Sequence[SelectedPaper],
    topics: Sequence[Topic],
    limit: int,
    existing_digest_papers: Sequence[DigestPaper] = (),
) -> list[SelectedPaper]:
    """Select up to limit Papers via Global Top-3 guarantee, Cross-Topic round-robin, and score fill."""
    if not qualified or limit <= 0:
        return []

    selected: list[SelectedPaper] = []
    selected_ids: set[str] = {entry.paper.paper_id for entry in existing_digest_papers}
    topic_counts: dict[str, int] = {topic.name: 0 for topic in topics}
    for existing in existing_digest_papers:
        for topic_name in existing.matched_topics:
            if topic_name in topic_counts:
                topic_counts[topic_name] += 1
    candidates_by_topic: dict[str, list[SelectedPaper]] = {topic.name: [] for topic in topics}
    for item in qualified:
        for matched in item.matched_topics:
            if matched.name in candidates_by_topic:
                candidates_by_topic[matched.name].append(item)

    def _add_paper(item: SelectedPaper) -> None:
        selected.append(item)
        selected_ids.add(item.paper.paper_id)
        for matched in item.matched_topics:
            topic_counts[matched.name] = topic_counts.get(matched.name, 0) + 1

    def _topic_under_cap(topic: Topic) -> bool:
        return topic.max_papers is None or topic_counts.get(topic.name, 0) < topic.max_papers

    def _next_for_topic(topic_name: str) -> SelectedPaper | None:
        for candidate in candidates_by_topic.get(topic_name, ()):
            if candidate.paper.paper_id not in selected_ids:
                return candidate
        return None

    # 1. Guarantee Global Top 3 highest-scoring qualifying Papers overall across the dated Digest.
    remaining_global_top_slots = max(0, min(3 - len(existing_digest_papers), limit))
    for candidate in qualified:
        if len(selected) >= remaining_global_top_slots:
            break
        if candidate.paper.paper_id not in selected_ids:
            _add_paper(candidate)

    initially_unrepresented = [topic for topic in topics if topic_counts.get(topic.name, 0) == 0]
    initially_represented = [topic for topic in topics if topic_counts.get(topic.name, 0) > 0]

    # 2a. Prioritize unrepresented Topics (zero selected Papers so far), honoring per-Topic caps.
    while len(selected) < limit:
        unrepresented_choices: list[tuple[tuple[int, int, str], int, SelectedPaper]] = []
        for idx, topic in enumerate(topics):
            if topic_counts.get(topic.name, 0) != 0 or not _topic_under_cap(topic):
                continue
            best_for_topic = _next_for_topic(topic.name)
            if best_for_topic is not None:
                unrepresented_choices.append((best_for_topic.rank_key(), idx, best_for_topic))
        if not unrepresented_choices:
            break
        unrepresented_choices.sort(key=lambda entry: (entry[0], entry[1]))
        _add_paper(unrepresented_choices[0][2])

    # 2b. Allocate remaining capacity round-robin across eligible Topics honoring per-Topic caps.
    round_robin_ring = [*initially_unrepresented, *initially_represented]
    while len(selected) < limit:
        progressed = False
        for topic in round_robin_ring:
            if len(selected) >= limit:
                break
            if not _topic_under_cap(topic):
                continue
            next_candidate = _next_for_topic(topic.name)
            if next_candidate is None:
                continue
            _add_paper(next_candidate)
            progressed = True
        if not progressed:
            break

    # 3. Fill any leftover capacity up to limit by descending score (canonical rank_key).
    if len(selected) < limit:
        for candidate in qualified:
            if len(selected) >= limit:
                break
            if candidate.paper.paper_id not in selected_ids:
                _add_paper(candidate)

    selected.sort(key=SelectedPaper.rank_key)
    return selected


def summarize_paper_abstract(
    *,
    stage_model: ResolvedStageModel,
    paper: Paper,
    matched_topics: Sequence[Topic],
) -> PaperSynthesis:
    """Run an isolated single-Paper pydantic-ai Summarizer invocation on an abstract."""
    agent: Agent[None, PaperSynthesis] = Agent(
        stage_model.model,
        output_type=stage_model.output_type(PaperSynthesis),
        instructions=SUMMARIZER_INSTRUCTIONS,
    )
    prompt = json.dumps(
        {
            "synthesis_basis": ABSTRACT_ONLY_BASIS,
            "matched_topics": [topic.to_prompt_dict() for topic in matched_topics],
            "paper": paper.to_summary_prompt_dict(),
        },
        indent=2,
    )
    result = agent.run_sync(prompt)
    return result.output.with_abstract_only_caveat()
