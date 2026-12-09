"""Top-level Harness Runner testing and execution seam."""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx

from daily_reading_list.agents import summarize_paper_abstract, triage_papers
from daily_reading_list.arxiv import ArxivSource
from daily_reading_list.config import (
    ModelResolver,
    build_default_model,
    load_models_config,
    load_topics_config,
    resolve_api_key,
)
from daily_reading_list.digest_store import SqliteDigestStore
from daily_reading_list.domain import DateWindow, DigestPaper
from daily_reading_list.renderer import write_digest_html


def _utc_now() -> datetime:
    return datetime.now(tz=UTC)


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
            msg = "Lookback window in days must be at least 1."
            raise ValueError(msg)

        topics_config = load_topics_config(self._workspace_dir / "topics.json")
        models_config = load_models_config(self._workspace_dir / "models.json")
        active_profile = models_config.get_active_profile()
        api_key = resolve_api_key(active_profile, self._env)
        model = self._model_resolver(active_profile, api_key)

        settings = topics_config.settings
        store = SqliteDigestStore(self._workspace_dir / "data" / "digests.sqlite3")
        now = self._clock()
        lookback_days = days if days is not None else settings.initial_lookback_days
        window = DateWindow(start=now - timedelta(days=lookback_days), end=now)

        with httpx.Client(transport=self._http_transport, timeout=30.0) as http_client:
            discovered_papers = ArxivSource(http_client).discover_papers(
                topics=topics_config.topics,
                window=window,
                candidate_limit=settings.per_source_candidate_limit,
            )

        seen_ids = store.get_seen_paper_ids()
        unseen_candidates = [p for p in discovered_papers if p.paper_id not in seen_ids]

        digest_date = now.date()
        remaining_slots = max(
            0,
            settings.max_papers_per_digest - store.count_digest_papers(digest_date),
        )
        scored_ids, selected_papers = triage_papers(
            model=model,
            topics=topics_config.topics,
            candidates=unseen_candidates,
            batch_size=settings.triage_batch_size,
            min_relevance_score=settings.min_relevance_score,
            limit=remaining_slots,
        )

        new_papers = [
            DigestPaper(
                paper=selected.paper,
                matched_topic=selected.matched_topic.name,
                relevance_score=selected.assessment.relevance_score,
                triage_rationale=selected.assessment.rationale,
                synthesis_basis="Abstract Only",
                brief=synthesis.brief,
                extended_summary=synthesis.extended_summary,
            )
            for selected in selected_papers
            for synthesis in [
                summarize_paper_abstract(
                    model=model,
                    paper=selected.paper,
                    matched_topic=selected.matched_topic,
                )
            ]
        ]

        persisted_digest = store.persist_digest_run(
            digest_date=digest_date,
            generated_at=now,
            seen_paper_ids=scored_ids,
            new_papers=new_papers,
        )
        return write_digest_html(
            output_dir=self._workspace_dir / "output",
            digest=persisted_digest,
        )
