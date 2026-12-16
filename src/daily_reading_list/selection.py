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

_MAX_RANK_SENTINEL: tuple[int, int, str] = (0, 0, "~")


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


@dataclass(frozen=True)
class _UnrepresentedTopicChoice:
    candidate: SelectedPaper
    topic_order: int

    def sort_key(self) -> tuple[tuple[int, int, str], int]:
        return (self.candidate.rank_key(), self.topic_order)


def select_digest_papers(
    *,
    qualified: Sequence[SelectedPaper],
    topics: Sequence[Topic],
    limit: int,
    existing_digest_papers: Sequence[DigestPaper] = (),
) -> list[SelectedPaper]:
    """Select up to limit Papers via Global Top-3 guarantee, Cross-Topic round-robin, and score fill."""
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

    def _add_paper(item: SelectedPaper) -> None:
        selected.append(item)
        selected_ids.add(item.paper.paper_id)
        for matched in item.matched_topics:
            topic_counts[matched.name] = topic_counts.get(matched.name, 0) + 1

    def _fill_by_rank(target_total: int) -> None:
        for candidate in ordered_candidates:
            if len(selected) >= target_total:
                break
            if candidate.paper.paper_id not in selected_ids:
                _add_paper(candidate)

    def _topic_under_cap(topic: Topic) -> bool:
        return topic.max_papers is None or topic_counts.get(topic.name, 0) < topic.max_papers

    def _next_for_topic(topic_name: str) -> SelectedPaper | None:
        for candidate in candidates_by_topic.get(topic_name, ()):
            if candidate.paper.paper_id not in selected_ids:
                return candidate
        return None

    # 1. Guarantee Global Top 3 highest-scoring qualifying Papers overall across the dated Digest.
    remaining_global_top_slots = max(0, min(3 - len(existing_digest_papers), limit))
    _fill_by_rank(remaining_global_top_slots)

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

    # 2b. Allocate remaining capacity round-robin across eligible Topics, ordered by current
    # representation count (so Topics below Global Top-3 winners catch up without double-picking
    # ahead of equally represented Topics) and best remaining candidate score.
    def _ring_order_key(indexed_topic: tuple[int, Topic]) -> tuple[int, tuple[int, int, str], int]:
        idx, topic = indexed_topic
        best_next = _next_for_topic(topic.name)
        best_rank = best_next.rank_key() if best_next is not None else _MAX_RANK_SENTINEL
        return (topic_counts.get(topic.name, 0), best_rank, idx)

    round_robin_ring = [
        topic for _, topic in sorted(enumerate(topics), key=_ring_order_key)
    ]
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


def select_personal_digest_papers(
    *,
    qualified: Sequence[SelectedPaper],
    topics: Sequence[Topic],
    limit: int,
    existing_digest_papers: Sequence[DigestPaper] = (),
) -> list[SelectedPaper]:
    """Select up to limit (0..3) Personal Digest Papers enforcing topic.max_papers across all steps."""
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

    def _can_select(candidate: SelectedPaper) -> bool:
        if candidate.paper.paper_id in selected_ids:
            return False
        return all(_topic_under_cap(matched) for matched in candidate.matched_topics)

    def _add_paper(item: SelectedPaper) -> None:
        selected.append(item)
        selected_ids.add(item.paper.paper_id)
        for matched in item.matched_topics:
            topic_counts[matched.name] = topic_counts.get(matched.name, 0) + 1

    def _next_for_topic(topic_name: str) -> SelectedPaper | None:
        for candidate in candidates_by_topic.get(topic_name, ()):
            if _can_select(candidate):
                return candidate
        return None

    # 1. Top-1 overall highest-scoring under-cap guarantee (when no existing Papers yet).
    if not existing_digest_papers and limit >= 1:
        for candidate in ordered_candidates:
            if _can_select(candidate):
                _add_paper(candidate)
                break

    # 2a. Cross-Topic spread across unrepresented under-cap Topics.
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

    # 2b. Under-cap round-robin across eligible Topics.
    def _ring_order_key(indexed_topic: tuple[int, Topic]) -> tuple[int, tuple[int, int, str], int]:
        idx, topic = indexed_topic
        best_next = _next_for_topic(topic.name)
        best_rank = best_next.rank_key() if best_next is not None else _MAX_RANK_SENTINEL
        return (topic_counts.get(topic.name, 0), best_rank, idx)

    round_robin_ring = [
        topic for _, topic in sorted(enumerate(topics), key=_ring_order_key)
    ]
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

    # 3. Under-cap score fill by canonical rank_key strictly respecting topic.max_papers.
    for candidate in ordered_candidates:
        if len(selected) >= limit:
            break
        if _can_select(candidate):
            _add_paper(candidate)

    selected.sort(key=SelectedPaper.rank_key)
    return selected
