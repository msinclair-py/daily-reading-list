"""Deterministic post-Triage Digest slot selection across matched Topics."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from daily_reading_list.domain import (
    DigestPaper,
    Paper,
    PaperTriageAssessment,
    Topic,
    paper_rank_key,
)

_MAX_RANK_SENTINEL: tuple[int, int, int, int, str] = (2, 0, 0, 0, "~")


@dataclass(frozen=True)
class SelectedPaper:
    """A Paper scored and selected by Triage for in-depth summarization."""

    paper: Paper
    assessment: PaperTriageAssessment
    matched_topics: tuple[Topic, ...]
    comparative_rank: int | None = None

    def rank_key(self) -> tuple[int, int, int, int, str]:
        score_neg, date_neg, paper_id = paper_rank_key(
            relevance_score=self.assessment.relevance_score,
            published_date=self.paper.published_date,
            paper_id=self.paper.paper_id,
        )
        if self.comparative_rank is not None:
            return (0, self.comparative_rank, score_neg, date_neg, paper_id)
        return (1, 0, score_neg, date_neg, paper_id)


@dataclass(frozen=True)
class _UnrepresentedTopicChoice:
    candidate: SelectedPaper
    topic_order: int

    def sort_key(self) -> tuple[tuple[int, int, int, int, str], int]:
        return (self.candidate.rank_key(), self.topic_order)


def _select_with_policy(
    *,
    qualified: Sequence[SelectedPaper],
    topics: Sequence[Topic],
    limit: int,
    existing_digest_papers: Sequence[DigestPaper],
    top_guarantee_slots: int,
    enforce_caps_globally: bool,
) -> list[SelectedPaper]:
    if not qualified or limit <= 0:
        return []

    ordered_candidates = sorted(qualified, key=SelectedPaper.rank_key)
    selected: list[SelectedPaper] = []
    selected_ids: set[str] = {entry.paper.paper_id for entry in existing_digest_papers}
    topic_counts: dict[str, int] = {topic.name: 0 for topic in topics}
    for existing in existing_digest_papers:
        for topic_name in existing.matched_topics:
            if topic_name in topic_counts:
                topic_counts[topic_name] += 1

    candidates_by_topic: dict[str, list[SelectedPaper]] = {topic.name: [] for topic in topics}
    for item in ordered_candidates:
        for matched in item.matched_topics:
            if matched.name in candidates_by_topic:
                candidates_by_topic[matched.name].append(item)

    def _topic_under_cap(topic: Topic) -> bool:
        return topic.max_papers is None or topic_counts.get(topic.name, 0) < topic.max_papers

    def _is_eligible(candidate: SelectedPaper) -> bool:
        if candidate.paper.paper_id in selected_ids:
            return False
        if not enforce_caps_globally:
            return True
        return all(_topic_under_cap(matched) for matched in candidate.matched_topics)

    def _add_paper(item: SelectedPaper) -> None:
        selected.append(item)
        selected_ids.add(item.paper.paper_id)
        for matched in item.matched_topics:
            topic_counts[matched.name] = topic_counts.get(matched.name, 0) + 1

    def _fill_by_rank(target_total: int) -> None:
        for candidate in ordered_candidates:
            if len(selected) >= target_total:
                break
            if _is_eligible(candidate):
                _add_paper(candidate)

    def _next_for_topic(topic_name: str) -> SelectedPaper | None:
        for candidate in candidates_by_topic.get(topic_name, ()):
            if _is_eligible(candidate):
                return candidate
        return None

    # 1. Guarantee top highest-scoring qualifying Paper(s) up to top_guarantee_slots.
    _fill_by_rank(top_guarantee_slots)

    # 2a. Prioritize unrepresented Topics (zero selected Papers so far), honoring per-Topic caps.
    while len(selected) < limit:
        choices = [
            _UnrepresentedTopicChoice(candidate=best_for_topic, topic_order=idx)
            for idx, topic in enumerate(topics)
            if topic_counts.get(topic.name, 0) == 0 and _topic_under_cap(topic)
            for best_for_topic in [_next_for_topic(topic.name)]
            if best_for_topic is not None
        ]
        if not choices:
            break
        winner = min(choices, key=_UnrepresentedTopicChoice.sort_key)
        _add_paper(winner.candidate)

    # 2b. Allocate remaining capacity round-robin across eligible under-cap Topics, ordered by
    # current representation count and best remaining candidate score.
    def _ring_order_key(
        indexed_topic: tuple[int, Topic],
    ) -> tuple[int, tuple[int, int, int, int, str], int]:
        idx, topic = indexed_topic
        best_next = _next_for_topic(topic.name)
        best_rank = best_next.rank_key() if best_next is not None else _MAX_RANK_SENTINEL
        return (topic_counts.get(topic.name, 0), best_rank, idx)

    round_robin_ring = [topic for _, topic in sorted(enumerate(topics), key=_ring_order_key)]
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
    _fill_by_rank(limit)

    selected.sort(key=SelectedPaper.rank_key)
    return selected


def select_digest_papers(
    *,
    qualified: Sequence[SelectedPaper],
    topics: Sequence[Topic],
    limit: int,
    existing_digest_papers: Sequence[DigestPaper] = (),
) -> list[SelectedPaper]:
    """Select up to limit Papers via Global Top-3 guarantee, Cross-Topic round-robin, and score fill."""
    top_slots = max(0, min(3 - len(existing_digest_papers), limit))
    return _select_with_policy(
        qualified=qualified,
        topics=topics,
        limit=limit,
        existing_digest_papers=existing_digest_papers,
        top_guarantee_slots=top_slots,
        enforce_caps_globally=False,
    )


def select_personal_digest_papers(
    *,
    qualified: Sequence[SelectedPaper],
    topics: Sequence[Topic],
    limit: int,
    existing_digest_papers: Sequence[DigestPaper] = (),
) -> list[SelectedPaper]:
    """Select up to limit (1..6) Personal Digest Papers enforcing topic.max_papers across all steps."""
    top_slots = 1 if (not existing_digest_papers and limit >= 1) else 0
    return _select_with_policy(
        qualified=qualified,
        topics=topics,
        limit=limit,
        existing_digest_papers=existing_digest_papers,
        top_guarantee_slots=top_slots,
        enforce_caps_globally=True,
    )
