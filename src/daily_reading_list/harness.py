"""Top-level Harness Runner testing and execution seam."""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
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
from daily_reading_list.domain import CuratedPaper, Paper, PaperTriageAssessment, Topic
from daily_reading_list.ledger import SqliteLedger
from daily_reading_list.renderer import render_digest_html


def _utc_now() -> datetime:
    return datetime.now(tz=UTC)


@dataclass(frozen=True)
class DigestRunResult:
    """Summary of a completed Harness Runner Digest execution."""

    digest_date: date
    index_html_path: Path
    dated_html_path: Path
    ledger_db_path: Path
    discovered_count: int
    skipped_seen_count: int
    triaged_count: int
    selected_count: int


@dataclass(frozen=True)
class _ScoredCandidate:
    paper: Paper
    relevance_score: int
    matched_topic: Topic
    rationale: str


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

    def run(self, *, days: int | None = None) -> DigestRunResult:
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

        ledger = SqliteLedger(self._workspace_dir / "data" / "ledger.sqlite3")
        now = self._clock()
        window_start = self._compute_window_start(
            now=now,
            days_override=days,
            initial_lookback_days=settings.initial_lookback_days,
            last_digest_timestamp=ledger.get_last_digest_timestamp(),
        )

        discovered_papers = self._discover_arxiv_papers(
            topics=topics_config.topics,
            window_start=window_start,
            window_end=now,
            per_source_candidate_limit=settings.per_source_candidate_limit,
        )

        seen_ids = ledger.get_seen_paper_ids()
        unseen_candidates = [p for p in discovered_papers if p.paper_id not in seen_ids]
        skipped_seen_count = len(discovered_papers) - len(unseen_candidates)

        assessments = run_triage_batches(
            model=model,
            topics=topics_config.topics,
            candidates=unseen_candidates,
            batch_size=settings.triage_batch_size,
        )
        selected_candidates = self._select_candidates(
            unseen_candidates=unseen_candidates,
            assessments=assessments,
            topics_by_name=topics_by_name,
            min_relevance_score=settings.min_relevance_score,
            max_papers_per_digest=settings.max_papers_per_digest,
        )

        curated_papers: list[CuratedPaper] = []
        for candidate in selected_candidates:
            synthesis = summarize_paper_abstract(
                model=model,
                paper=candidate.paper,
                matched_topic=candidate.matched_topic,
            )
            curated_papers.append(
                CuratedPaper(
                    paper=candidate.paper,
                    matched_topic=candidate.matched_topic.name,
                    relevance_score=candidate.relevance_score,
                    triage_rationale=candidate.rationale,
                    synthesis_basis="Abstract Only",
                    brief=synthesis.brief,
                    extended_summary=synthesis.extended_summary,
                )
            )

        digest_date = now.date()
        persisted_digest = ledger.persist_digest_run(
            digest_date=digest_date,
            generated_at=now,
            evaluated_papers=unseen_candidates,
            curated_papers=curated_papers,
        )

        output_dir = self._workspace_dir / "output"
        output_dir.mkdir(parents=True, exist_ok=True)
        html_content = render_digest_html(persisted_digest)

        dated_html_path = output_dir / f"{digest_date.isoformat()}.html"
        index_html_path = output_dir / "index.html"
        dated_html_path.write_text(html_content, encoding="utf-8")
        index_html_path.write_text(html_content, encoding="utf-8")

        return DigestRunResult(
            digest_date=digest_date,
            index_html_path=index_html_path,
            dated_html_path=dated_html_path,
            ledger_db_path=ledger.db_path,
            discovered_count=len(discovered_papers),
            skipped_seen_count=skipped_seen_count,
            triaged_count=len(unseen_candidates),
            selected_count=len(curated_papers),
        )

    def _discover_arxiv_papers(
        self,
        *,
        topics: Sequence[Topic],
        window_start: datetime,
        window_end: datetime,
        per_source_candidate_limit: int,
    ) -> list[Paper]:
        discovered_by_id: dict[str, Paper] = {}
        with httpx.Client(transport=self._http_transport, timeout=30.0) as http_client:
            arxiv_source = ArxivSource(http_client)
            for topic in topics:
                topic_papers = arxiv_source.fetch_topic_candidates(
                    topic=topic,
                    window_start=window_start,
                    window_end=window_end,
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
        max_papers_per_digest: int,
    ) -> list[_ScoredCandidate]:
        scored: list[_ScoredCandidate] = []
        for paper in unseen_candidates:
            assessment = assessments.get(paper.paper_id)
            if assessment is None or assessment.relevance_score < min_relevance_score:
                continue
            matched_topic = topics_by_name.get(
                assessment.matched_topic,
                topics_by_name[paper.candidate_topics[0]],
            )
            scored.append(
                _ScoredCandidate(
                    paper=paper,
                    relevance_score=assessment.relevance_score,
                    matched_topic=matched_topic,
                    rationale=assessment.rationale,
                )
            )

        scored.sort(
            key=lambda item: (
                -item.relevance_score,
                -item.paper.published_date.toordinal(),
                item.paper.paper_id,
            )
        )
        return scored[:max_papers_per_digest]

    @staticmethod
    def _compute_window_start(
        *,
        now: datetime,
        days_override: int | None,
        initial_lookback_days: int,
        last_digest_timestamp: datetime | None,
    ) -> datetime:
        if days_override is not None:
            return now - timedelta(days=days_override)
        default_window_start = now - timedelta(days=initial_lookback_days)
        if last_digest_timestamp is None:
            return default_window_start
        return min(last_digest_timestamp, default_window_start)
