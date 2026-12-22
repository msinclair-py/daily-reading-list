"""Bounded pydantic-ai Triage and isolated single-Paper Summarizer stages."""

from __future__ import annotations

import json
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

from pydantic_ai import Agent, ModelRetry, RunContext
from pydantic_ai.usage import UsageLimits

from daily_reading_list.config import ResolvedStageModel
from daily_reading_list.domain import (
    ABSTRACT_ONLY_BASIS,
    FULL_TEXT_BASIS,
    DigestPaper,
    Feedback,
    FeedbackSentiment,
    Paper,
    PaperSynthesis,
    PaperTriageAssessment,
    SynthesisBasis,
    Topic,
    TriageBatchOutput,
)
from daily_reading_list.full_text import (
    ExtractedFullText,
    ReadSectionNotFound,
    ReadSectionSuccess,
    SearchPaperResult,
    SectionTocEntry,
)
from daily_reading_list.selection import (
    SelectedPaper,
    select_digest_papers,
    select_personal_digest_papers,
)
from daily_reading_list.sources import normalize_arxiv_base_id, normalize_doi

__all__ = [
    "ABSTRACT_ONLY_SUMMARIZER_INSTRUCTIONS",
    "FULL_TEXT_SUMMARIZER_INSTRUCTIONS",
    "PERSONAL_TRIAGE_FEEDBACK_INSTRUCTIONS",
    "TOOL_SUMMARIZER_INSTRUCTIONS",
    "TRIAGE_INSTRUCTIONS",
    "SelectedPaper",
    "select_batch_feedback_examples",
    "summarize_paper",
    "triage_papers",
]

TRIAGE_INSTRUCTIONS = (
    "You perform Triage for a daily research literature Digest. "
    "Score every candidate Paper in candidate_papers from 1 to 10 against the reader's Topic "
    "natural-language intents, list all genuinely matching Topics in matched_topics from each "
    "Paper's candidate_topics (in descending order of relevance), and provide a concise one-line "
    "rationale. Echo each Paper's exact paper_id unchanged, include every candidate Paper once, "
    "and never include Topics in matched_topics that do not appear in that Paper's candidate_topics."
)

PERSONAL_TRIAGE_FEEDBACK_INSTRUCTIONS = (
    f"{TRIAGE_INSTRUCTIONS} "
    "When reader_feedback_examples is provided, use it strictly as a bounded (±1 to ±2 point) "
    "preference calibrator subordinated to current Topic intents: "
    "(1) Never emit assessments for items in reader_feedback_examples — return assessments ONLY "
    "for candidate_papers. "
    "(2) Anchor baseline 1..10 relevance strictly to Topic.intent first so off-topic candidates "
    "(baseline <= 4) never cross the relevance threshold via 'up' similarity alone. "
    "(3) Apply 'down' penalties (-1 to -2 points) ONLY to narrow recurring study designs, traits, "
    "or framings shared with disliked examples; never suppress an entire parent Topic or penalize "
    "a candidate that squarely satisfies a distinct clause of Topic.intent."
)

ABSTRACT_ONLY_SUMMARIZER_INSTRUCTIONS = (
    "You synthesize a single selected scholarly Paper into a concise Brief (2-3 sentence takeaway hook) "
    "and an in-depth structured Extended Summary addressing relevance across all matched_topics. "
    "Only the public abstract is provided for this Paper (Abstract Only synthesis), so "
    "limitations_and_caveats must explicitly note that findings are synthesized from the abstract "
    "alone without full-text inspection."
)

FULL_TEXT_SUMMARIZER_INSTRUCTIONS = (
    "You synthesize a single selected scholarly Paper from its extracted Full Text sections into a "
    "concise Brief (2-3 sentence takeaway hook) and an in-depth structured Extended Summary "
    "addressing relevance across all matched_topics. Ground problem_and_motivation, "
    "methodology_and_approach, key_findings, and limitations_and_caveats in the extracted sections."
)

TOOL_SUMMARIZER_INSTRUCTIONS = (
    "You synthesize a single selected scholarly Paper from its parsed Full Text sections into a "
    "concise Brief (2-3 sentence takeaway hook) and an in-depth structured Extended Summary "
    "addressing relevance across all matched_topics. Inspect the Paper's sections using "
    "list_sections, read_section, and search_paper so methodology_and_approach, key_findings, "
    "and limitations_and_caveats reflect concrete details from the full text."
)

_AGENT_OUTPUT_RETRIES = 3
_SUMMARIZER_TOOL_REQUEST_LIMIT = 12


@dataclass(frozen=True)
class _TriageBatchDeps:
    candidates_by_id: dict[str, Paper]
    aliases_to_id: dict[str, str]
    min_relevance_score: int


def _build_triage_alias_map(batch: Sequence[Paper]) -> dict[str, str]:
    counts: dict[str, int] = {}
    owner: dict[str, str] = {}
    for paper in batch:
        candidate_keys = {paper.paper_id.lower()}
        if paper.doi:
            norm_doi = normalize_doi(paper.doi)
            if norm_doi:
                candidate_keys.add(norm_doi)
                candidate_keys.add(f"doi:{norm_doi}")
        if paper.arxiv_id:
            norm_arxiv = normalize_arxiv_base_id(paper.arxiv_id)
            if norm_arxiv:
                candidate_keys.add(norm_arxiv)
        for key in candidate_keys:
            counts[key] = counts.get(key, 0) + 1
            owner[key] = paper.paper_id
    return {key: pid for key, pid in owner.items() if counts[key] == 1}


def _resolve_triage_paper_id(
    raw_id: str,
    *,
    candidates_by_id: dict[str, Paper],
    aliases_to_id: dict[str, str],
) -> str | None:
    stripped = raw_id.strip()
    if stripped in candidates_by_id:
        return stripped
    lowered = stripped.lower()
    if lowered in aliases_to_id:
        return aliases_to_id[lowered]
    norm_arxiv = normalize_arxiv_base_id(stripped)
    if norm_arxiv in candidates_by_id:
        return norm_arxiv
    if norm_arxiv in aliases_to_id:
        return aliases_to_id[norm_arxiv]
    norm_doi = normalize_doi(stripped)
    if norm_doi:
        if f"doi:{norm_doi}" in candidates_by_id:
            return f"doi:{norm_doi}"
        if norm_doi in aliases_to_id:
            return aliases_to_id[norm_doi]
    return None


_FEEDBACK_ABSTRACT_EXCERPT_LIMIT = 400
_MAX_FEEDBACK_PER_SENTIMENT = 6


def _truncate_abstract_excerpt(abstract: str, *, max_chars: int = _FEEDBACK_ABSTRACT_EXCERPT_LIMIT) -> str:
    cleaned = " ".join(abstract.split())
    if len(cleaned) <= max_chars:
        return cleaned
    ellipsis = "..."
    usable = max(1, max_chars - len(ellipsis))
    trimmed = cleaned[:usable].rstrip()
    last_space = trimmed.rfind(" ")
    if last_space >= usable // 2:
        trimmed = trimmed[:last_space].rstrip()
    return f"{trimmed}{ellipsis}"


def select_batch_feedback_examples(
    *,
    feedback_items: Sequence[Feedback],
    batch_topics: Sequence[Topic],
) -> list[dict[str, Any]]:
    """Deterministically select <= 12 paper_id-free Feedback examples (<= 6 up, <= 6 down) for a Triage batch."""
    if not feedback_items or not batch_topics:
        return []

    ordered_feedback = sorted(
        feedback_items,
        key=lambda item: (-item.updated_at.timestamp(), item.paper_id),
    )

    eligible_rows: list[tuple[Feedback, list[str]]] = []
    for item in ordered_feedback:
        snap = item.snapshot
        combined_text = f"{snap.title}\n{snap.abstract}"
        if any(topic.excludes_text(combined_text) for topic in batch_topics):
            continue

        matched_topic_names: list[str] = []
        origin_lower = (
            {name.lower() for name in snap.origin_matched_topics}
            if snap.origin_digest_kind == "personal"
            else set()
        )
        match_probe = f"{snap.title} {snap.abstract}"
        for topic in batch_topics:
            if topic.name.lower() in origin_lower or topic.matches_text(match_probe):
                matched_topic_names.append(topic.name)
        eligible_rows.append((item, matched_topic_names))

    selected_examples: list[dict[str, Any]] = []
    for target_sentiment in ("up", "down"):
        sentiment_typed: FeedbackSentiment = "up" if target_sentiment == "up" else "down"
        sentiment_rows = [
            (item, matched)
            for item, matched in eligible_rows
            if item.sentiment == sentiment_typed
        ]
        if not sentiment_rows:
            continue

        topic_matched = [(item, matched) for item, matched in sentiment_rows if matched]
        if not topic_matched:
            continue

        chosen_for_sentiment: list[tuple[Feedback, list[str]]] = []
        queues: dict[str, deque[tuple[Feedback, list[str]]]] = {
            topic.name: deque(
                (item, matched)
                for item, matched in topic_matched
                if topic.name in matched
            )
            for topic in batch_topics
        }
        chosen_ids: set[str] = set()
        while len(chosen_for_sentiment) < _MAX_FEEDBACK_PER_SENTIMENT:
            added_in_pass = False
            for topic in batch_topics:
                q = queues[topic.name]
                while q and q[0][0].paper_id in chosen_ids:
                    q.popleft()
                if not q:
                    continue
                picked = q.popleft()
                chosen_ids.add(picked[0].paper_id)
                chosen_for_sentiment.append(picked)
                added_in_pass = True
                if len(chosen_for_sentiment) >= _MAX_FEEDBACK_PER_SENTIMENT:
                    break
            if not added_in_pass:
                break

        for item, matched in chosen_for_sentiment:
            selected_examples.append(
                {
                    "sentiment": item.sentiment,
                    "title": item.snapshot.title,
                    "abstract_excerpt": _truncate_abstract_excerpt(item.snapshot.abstract),
                    "brief_takeaway": item.snapshot.brief_takeaway,
                    "matched_profile_topics": matched,
                }
            )

    return selected_examples


def _build_triage_batches(
    *,
    candidates: Sequence[Paper],
    topics: Sequence[Topic],
    topics_by_name: dict[str, Topic],
    batch_size: int,
    selection_mode: Literal["shared", "personal"],
) -> list[tuple[list[Topic], list[Paper]]]:
    """Partition candidates into bounded Triage batches (per-Topic for Personal Digests)."""
    batches: list[tuple[list[Topic], list[Paper]]] = []
    if selection_mode == "personal":
        for topic in topics:
            scoped_candidates = [
                paper.model_copy(update={"candidate_topics": [topic.name]})
                for paper in candidates
                if topic.name in paper.candidate_topics
            ]
            for start in range(0, len(scoped_candidates), batch_size):
                batches.append(([topic], scoped_candidates[start : start + batch_size]))
        return batches

    for start in range(0, len(candidates), batch_size):
        batch = list(candidates[start : start + batch_size])
        eligible_topic_names = {
            topic_name
            for paper in batch
            for topic_name in paper.candidate_topics
            if topic_name in topics_by_name
        }
        batch_topics = [
            topics_by_name[name]
            for name in topics_by_name
            if name in eligible_topic_names
        ]
        batches.append((batch_topics, batch))
    return batches


def _merge_paper_assessments(
    assessments: Sequence[PaperTriageAssessment],
    *,
    min_relevance_score: int,
) -> PaperTriageAssessment:
    """Merge per-Topic Triage assessments for a multi-Topic candidate Paper."""
    if len(assessments) == 1:
        return assessments[0]

    ordered = sorted(
        enumerate(assessments),
        key=lambda pair: (-pair[1].relevance_score, pair[0]),
    )
    primary = ordered[0][1]

    qualifying_topics: list[str] = []
    fallback_topics: list[str] = []
    for _, item in ordered:
        target = qualifying_topics if item.relevance_score >= min_relevance_score else fallback_topics
        for topic_name in item.matched_topics:
            if topic_name not in target:
                target.append(topic_name)

    merged_topics = qualifying_topics if qualifying_topics else fallback_topics
    return primary.model_copy(update={"matched_topics": merged_topics})


def triage_papers(
    *,
    stage_model: ResolvedStageModel,
    topics: Sequence[Topic],
    candidates: Sequence[Paper],
    batch_size: int,
    min_relevance_score: int,
    limit: int,
    existing_digest_papers: Sequence[DigestPaper] = (),
    selection_mode: Literal["shared", "personal"] = "shared",
    feedback_items: Sequence[Feedback] = (),
) -> tuple[list[str], list[SelectedPaper]]:
    """Score unseen candidate Papers in bounded batches and select Digest Papers up to limit."""
    if not candidates or limit <= 0:
        return [], []

    topics_by_name = {topic.name: topic for topic in topics}
    raw_assessments_by_id: dict[str, list[PaperTriageAssessment]] = {}
    active_feedback = feedback_items if selection_mode == "personal" else ()
    instructions = (
        PERSONAL_TRIAGE_FEEDBACK_INSTRUCTIONS
        if active_feedback
        else TRIAGE_INSTRUCTIONS
    )

    agent: Agent[_TriageBatchDeps, TriageBatchOutput] = Agent(
        stage_model.model,
        output_type=stage_model.output_type(TriageBatchOutput),
        deps_type=_TriageBatchDeps,
        instructions=instructions,
        retries=_AGENT_OUTPUT_RETRIES,
    )

    @agent.output_validator
    def _validate_triage_batch(
        ctx: RunContext[_TriageBatchDeps],
        output: TriageBatchOutput,
    ) -> TriageBatchOutput:
        candidates_by_id = ctx.deps.candidates_by_id
        aliases_to_id = ctx.deps.aliases_to_id
        normalized_assessments: list[PaperTriageAssessment] = []
        seen_ids: set[str] = set()
        errors: list[str] = []
        for item in output.assessments:
            normalized_id = _resolve_triage_paper_id(
                item.paper_id,
                candidates_by_id=candidates_by_id,
                aliases_to_id=aliases_to_id,
            )
            if normalized_id is None:
                errors.append(
                    f"Unknown paper_id '{item.paper_id}'; "
                    f"expected one of {list(candidates_by_id.keys())}."
                )
                continue
            candidate = candidates_by_id[normalized_id]
            if normalized_id in seen_ids:
                errors.append(
                    f"Duplicate Triage assessment for paper_id '{normalized_id}'; "
                    "return a single merged assessment listing all matched_topics."
                )
                continue
            seen_ids.add(normalized_id)

            cleaned_topics = list(
                dict.fromkeys(t.strip() for t in item.matched_topics if t.strip())
            )
            invalid_topics = [
                topic_name
                for topic_name in cleaned_topics
                if topic_name not in candidate.candidate_topics
            ]
            if invalid_topics:
                errors.append(
                    f"Paper '{normalized_id}' matched_topics {invalid_topics} "
                    f"must belong to its eligible candidate_topics: {candidate.candidate_topics}."
                )
                continue
            if item.relevance_score >= ctx.deps.min_relevance_score and not cleaned_topics:
                errors.append(
                    f"Paper '{normalized_id}' scored {item.relevance_score} and must specify at "
                    f"least one matched Topic from {candidate.candidate_topics}."
                )
                continue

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
            errors.append(f"Missing Triage assessments for candidate paper_ids: {missing_ids}.")
        if errors:
            raise ModelRetry("\n".join(errors))
        return TriageBatchOutput(assessments=normalized_assessments)

    for batch_topics, batch in _build_triage_batches(
        candidates=candidates,
        topics=topics,
        topics_by_name=topics_by_name,
        batch_size=batch_size,
        selection_mode=selection_mode,
    ):
        batch_by_id = {paper.paper_id: paper for paper in batch}
        batch_aliases = _build_triage_alias_map(batch)
        batch_topics_payload = [topic.to_prompt_dict() for topic in batch_topics]
        prompt_obj: dict[str, Any] = {
            "topics": batch_topics_payload,
            "candidate_papers": [paper.to_triage_prompt_dict() for paper in batch],
        }
        if active_feedback:
            batch_examples = select_batch_feedback_examples(
                feedback_items=active_feedback,
                batch_topics=batch_topics,
            )
            if batch_examples:
                prompt_obj["reader_feedback_examples"] = batch_examples
        prompt = json.dumps(prompt_obj, indent=2)
        result = agent.run_sync(
            prompt,
            deps=_TriageBatchDeps(
                candidates_by_id=batch_by_id,
                aliases_to_id=batch_aliases,
                min_relevance_score=min_relevance_score,
            ),
        )
        for assessment in result.output.assessments:
            raw_assessments_by_id.setdefault(assessment.paper_id, []).append(assessment)

    assessments_by_id: dict[str, PaperTriageAssessment] = {
        paper_id: _merge_paper_assessments(items, min_relevance_score=min_relevance_score)
        for paper_id, items in raw_assessments_by_id.items()
    }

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

    selector = (
        select_personal_digest_papers
        if selection_mode == "personal"
        else select_digest_papers
    )
    selected = selector(
        qualified=qualified,
        topics=topics,
        limit=limit,
        existing_digest_papers=existing_digest_papers,
    )
    return scored_ids, selected


def _run_tool_equipped_summarizer(
    *,
    stage_model: ResolvedStageModel,
    paper: Paper,
    matched_topics: Sequence[Topic],
    full_text: ExtractedFullText,
) -> PaperSynthesis:
    agent: Agent[ExtractedFullText, PaperSynthesis] = Agent(
        stage_model.model,
        output_type=stage_model.output_type(PaperSynthesis),
        deps_type=ExtractedFullText,
        instructions=TOOL_SUMMARIZER_INSTRUCTIONS,
        retries=_AGENT_OUTPUT_RETRIES,
    )

    @agent.tool
    def list_sections(ctx: RunContext[ExtractedFullText]) -> list[SectionTocEntry]:
        """List all parsed sections of the Paper with section_id, heading, and character count."""
        return ctx.deps.table_of_contents()

    @agent.tool
    def read_section(
        ctx: RunContext[ExtractedFullText],
        section: str,
    ) -> ReadSectionSuccess | ReadSectionNotFound:
        """Read the full cleaned text of a specific section by section_id or heading."""
        return ctx.deps.read_section(section)

    @agent.tool
    def search_paper(ctx: RunContext[ExtractedFullText], query: str) -> SearchPaperResult:
        """Search across all parsed sections of the Paper for a keyword or phrase."""
        return ctx.deps.search(query)

    prompt = json.dumps(
        {
            "synthesis_basis": FULL_TEXT_BASIS,
            "matched_topics": [topic.to_prompt_dict() for topic in matched_topics],
            "paper": paper.to_summary_prompt_dict(),
            "full_text_mode": "tools",
            "table_of_contents": full_text.table_of_contents(),
        },
        indent=2,
    )
    result = agent.run_sync(
        prompt,
        deps=full_text,
        usage_limits=UsageLimits(request_limit=_SUMMARIZER_TOOL_REQUEST_LIMIT),
    )
    return result.output


def summarize_paper(
    *,
    stage_model: ResolvedStageModel,
    paper: Paper,
    matched_topics: Sequence[Topic],
    full_text: ExtractedFullText | None = None,
) -> tuple[SynthesisBasis, PaperSynthesis]:
    """Run an isolated single-Paper pydantic-ai Summarizer invocation."""
    if full_text is None:
        return (
            ABSTRACT_ONLY_BASIS,
            _summarize_paper_abstract(
                stage_model=stage_model,
                paper=paper,
                matched_topics=matched_topics,
            ),
        )

    if full_text.exceeds_inline_threshold and stage_model.profile.supports_tools:
        return (
            FULL_TEXT_BASIS,
            _run_tool_equipped_summarizer(
                stage_model=stage_model,
                paper=paper,
                matched_topics=matched_topics,
                full_text=full_text,
            ),
        )

    trimmed = full_text.trimmed_inline_sections()
    agent: Agent[None, PaperSynthesis] = Agent(
        stage_model.model,
        output_type=stage_model.output_type(PaperSynthesis),
        instructions=FULL_TEXT_SUMMARIZER_INSTRUCTIONS,
        retries=_AGENT_OUTPUT_RETRIES,
    )
    prompt = json.dumps(
        {
            "synthesis_basis": FULL_TEXT_BASIS,
            "matched_topics": [topic.to_prompt_dict() for topic in matched_topics],
            "paper": paper.to_summary_prompt_dict(),
            "full_text_mode": "inline",
            "truncated": trimmed.truncated,
            "full_text_sections": trimmed.sections,
        },
        indent=2,
    )
    result = agent.run_sync(prompt)
    return FULL_TEXT_BASIS, result.output


def _summarize_paper_abstract(
    *,
    stage_model: ResolvedStageModel,
    paper: Paper,
    matched_topics: Sequence[Topic],
) -> PaperSynthesis:
    """Run an isolated single-Paper pydantic-ai Summarizer invocation on an abstract."""
    agent: Agent[None, PaperSynthesis] = Agent(
        stage_model.model,
        output_type=stage_model.output_type(PaperSynthesis),
        instructions=ABSTRACT_ONLY_SUMMARIZER_INSTRUCTIONS,
        retries=_AGENT_OUTPUT_RETRIES,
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
