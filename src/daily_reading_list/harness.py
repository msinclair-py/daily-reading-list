"""Top-level Harness Runner testing and execution seam."""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx

from daily_reading_list.agents import run_triage_batches, summarize_paper_abstract
from daily_reading_list.arxiv import ArxivSource
from daily_reading_list.config import (
    ModelResolver,
    build_default_model,
    load_models_config,
    load_topics_config,
    resolve_api_key,
)
from daily_reading_list.domain import (
    DateWindow,
    DigestEntry,
    Paper,
    PaperTriageAssessment,
    Topic,
)
from daily_reading_list.ledger import SqliteDigestStore
from daily_reading_list.renderer import render_digest_html


def _utc_now() -> datetime:
    return datetime.now(tz=UTC)


@dataclass(frozen=True)
class _SelectedCandidate:
    paper: Paper
    assessment: PaperTriageAssessment
    matched_topic: Topic


class HarnessRunner:
    """Coordinates deterministic Source discovery, bounded LLM stages, SQLite, and HTML rendering."""

    def __init__(
        self,
        *,
        workspace_dir: Path | None = None,
        env: Mapping[str, str] | None = None,
        http_transport: httpx.BaseTransport | None = None,
        model_resolver: ModelResolver | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._workspace_dir = (workspace_dir or Path.cwd()).resolve()
        self._env: Mapping[str, str] = os.environ if env is None else env
        self._http_transport = http_transport
        self._model_resolver: ModelResolver = model_resolver or build_default_model
        self._clock: Callable[[], datetime] = clock or _utc_now

    def run(self, *, days: int | None = None) -> Path:
        if days is not None and days < 1:
            msg = "--days lookback window must be at least 1."
            raise ValueError(msg)

        topics_config = load_topics_config(self._workspace_dir / "topics.json")
        models_config = load_models_config(self._workspace_dir / "models.json")
        active_profile = models_config.get_active_profile()
        api_key = resolve_api_key(active_profile, self._env)
        model = self._model_resolver(active_profile, api_key)

        settings = topics_config.settings
        topics_by_name: dict[str, Topic] = {topic.name: topic for topic in topics_config.topics}

        store = SqliteDigestStore(self._workspace_dir / "data" / "ledger.sqlite3")
        now = self._clock()
        lookback_days = days if days is not None else settings.initial_lookback_days
        window = DateWindow(start=now - timedelta(days=lookback_days), end=now)

        discovered_papers = self._discover_arxiv_papers(
            topics=topics_config.topics,
            window=window,
            per_source_candidate_limit=settings.per_source_candidate_limit,
        )

        seen_ids = store.get_seen_paper_ids()
        unseen_candidates = [p for p in discovered_papers if p.paper_id not in seen_ids]

        digest_date = now.date()
        remaining_slots = max(
            0,
            settings.max_papers_per_digest - store.count_digest_papers(digest_date),
        )
        assessments = (
            run_triage_batches(
                model=model,
                topics=topics_config.topics,
                candidates=unseen_candidates,
                batch_size=settings.triage_batch_size,
            )
            if remaining_slots > 0
            else {}
        )
        scored_papers = [p for p in unseen_candidates if p.paper_id in assessments]
        selected_candidates = self._select_candidates(
            unseen_candidates=scored_papers,
            assessments=assessments,
            topics_by_name=topics_by_name,
            min_relevance_score=settings.min_relevance_score,
            limit=remaining_slots,
        )

        new_entries: list[DigestEntry] = []
        for selected in selected_candidates:
            synthesis = summarize_paper_abstract(
                model=model,
                paper=selected.paper,
                matched_topic=selected.matched_topic,
            )
            new_entries.append(
                DigestEntry(
                    paper=selected.paper,
                    matched_topic=selected.matched_topic.name,
                    relevance_score=selected.assessment.relevance_score,
                    triage_rationale=selected.assessment.rationale,
                    synthesis_basis="Abstract Only",
                    brief=synthesis.brief,
                    extended_summary=synthesis.extended_summary,
                )
            )

        persisted_digest = store.persist_digest_run(
            digest_date=digest_date,
            generated_at=now,
            scored_papers=scored_papers,
            new_entries=new_entries,
        )

        output_dir = self._workspace_dir / "output"
        output_dir.mkdir(parents=True, exist_ok=True)
        html_content = render_digest_html(persisted_digest)

        dated_html_path = output_dir / f"{digest_date.isoformat()}.html"
        index_html_path = output_dir / "index.html"
        dated_html_path.write_text(html_content, encoding="utf-8")
        index_html_path.write_text(html_content, encoding="utf-8")
        return index_html_path

    def _discover_arxiv_papers(
        self,
        *,
        topics: Sequence[Topic],
        window: DateWindow,
        per_source_candidate_limit: int,
    ) -> list[Paper]:
        discovered_by_id: dict[str, Paper] = {}
        with httpx.Client(transport=self._http_transport, timeout=30.0) as http_client:
            arxiv_source = ArxivSource(http_client)
            for topic in topics:
                topic_papers = arxiv_source.fetch_topic_candidates(
                    topic=topic,
                    window=window,
                    candidate_limit=per_source_candidate_limit,
                )
                for paper in topic_papers:
                    existing = discovered_by_id.get(paper.paper_id)
                    if existing is None:
                        discovered_by_id[paper.paper_id] = paper
                    elif topic.name not in existing.candidate_topics:
                        existing.candidate_topics.append(topic.name)
        return list(discovered_by_id.values())

    @staticmethod
    def _select_candidates(
        *,
        unseen_candidates: Sequence[Paper],
        assessments: Mapping[str, PaperTriageAssessment],
        topics_by_name: Mapping[str, Topic],
        min_relevance_score: int,
        limit: int,
    ) -> list[_SelectedCandidate]:
        if limit <= 0:
            return []
        scored: list[_SelectedCandidate] = []
        for paper in unseen_candidates:
            assessment = assessments.get(paper.paper_id)
            if assessment is None or assessment.relevance_score < min_relevance_score:
                continue
            topic_name = (
                assessment.matched_topic
                if assessment.matched_topic in paper.candidate_topics
                and assessment.matched_topic in topics_by_name
                else paper.candidate_topics[0]
            )
            scored.append(
                _SelectedCandidate(
                    paper=paper,
                    assessment=assessment,
                    matched_topic=topics_by_name[topic_name],
                )
            )

        scored.sort(
            key=lambda item: (
                -item.assessment.relevance_score,
                -item.paper.published_date.toordinal(),
                item.paper.paper_id,
            )
        )
        return scored[:limit]
