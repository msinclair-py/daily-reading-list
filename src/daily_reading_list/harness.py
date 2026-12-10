"""Top-level Harness Runner testing and execution seam."""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path

import httpx

from daily_reading_list.agents import summarize_paper_abstract, triage_papers
from daily_reading_list.config import (
    AlcfTokenResolver,
    ModelResolver,
    build_default_model,
    load_models_config,
    load_topics_config,
)
from daily_reading_list.digest_store import SqliteDigestStore
from daily_reading_list.domain import Digest, DigestPaper, Paper
from daily_reading_list.identity import deduplicate_discovered_papers
from daily_reading_list.renderer import (
    RenderedDigestSite,
    write_digest_site,
    write_dry_run_preview_html,
)
from daily_reading_list.scheduler import (
    DEFAULT_SCHEDULE_TIME,
    LaunchctlOsHooks,
    OsHooks,
    ScheduleStatus,
    ScheduleTime,
    inspect_launchd_schedule,
    install_launchd_schedule,
    uninstall_launchd_schedule,
)
from daily_reading_list.sources import build_sources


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
        alcf_token_resolver: AlcfTokenResolver | None = None,
        clock: Callable[[], datetime] | None = None,
        os_hooks: OsHooks | None = None,
    ) -> None:
        self._workspace_dir = (workspace_dir or Path.cwd()).resolve()
        self._env: Mapping[str, str] = os.environ if env is None else env
        self._http_transport = http_transport
        self._model_resolver: ModelResolver = model_resolver or build_default_model
        self._alcf_token_resolver = alcf_token_resolver
        self._clock: Callable[[], datetime] = clock or _utc_now
        self._os_hooks = os_hooks

    def _active_os_hooks(self) -> OsHooks:
        if self._os_hooks is None:
            self._os_hooks = LaunchctlOsHooks(env=self._env)
        return self._os_hooks

    @property
    def _output_dir(self) -> Path:
        return self._workspace_dir / "output"

    def _open_store(self, *, read_only: bool = False) -> SqliteDigestStore:
        return SqliteDigestStore(
            self._workspace_dir / "data" / "digests.sqlite3",
            read_only=read_only,
        )

    def _render_persisted_site(self, store: SqliteDigestStore) -> RenderedDigestSite:
        return write_digest_site(
            output_dir=self._output_dir,
            digests=store.list_digests(),
        )

    def run(self, *, days: int | None = None, dry_run: bool = False) -> Path:
        if days is not None and days < 1:
            msg = "Lookback window in days must be at least 1."
            raise ValueError(msg)

        topics_config = load_topics_config(self._workspace_dir / "topics.json")
        models_config = load_models_config(self._workspace_dir / "models.json")
        triage_stage, summarizer_stage = models_config.resolve_stage_models(
            env=self._env,
            model_resolver=self._model_resolver,
            alcf_token_resolver=self._alcf_token_resolver,
        )

        settings = topics_config.settings
        store = self._open_store(read_only=dry_run)
        now = self._clock()
        window = settings.compute_lookback_window(
            now=now,
            days_override=days,
            last_digest_timestamp=store.get_latest_digest_timestamp(),
        )

        discovered_papers: list[Paper] = []
        with httpx.Client(
            transport=self._http_transport,
            headers={"User-Agent": "daily-reading-list/0.1.0"},
            timeout=30.0,
        ) as http_client:
            for source in build_sources(
                client=http_client,
                mailto=settings.mailto,
                rss_feeds=settings.rss_feeds,
            ):
                discovered_papers.extend(
                    source.discover_papers(
                        topics=topics_config.topics,
                        window=window,
                        candidate_limit=settings.per_source_candidate_limit,
                    )
                )

        deduplicated_candidates = deduplicate_discovered_papers(discovered_papers)
        seen_identity = store.get_seen_identity()
        already_seen_candidates = [
            candidate
            for candidate in deduplicated_candidates
            if candidate.identity.overlaps(seen_identity)
        ]
        unseen_by_id = {
            candidate.paper.paper_id: candidate
            for candidate in deduplicated_candidates
            if not candidate.identity.overlaps(seen_identity)
        }
        unseen_candidates = [candidate.paper for candidate in unseen_by_id.values()]

        digest_date = now.date()
        existing_digest = None if dry_run else store.find_digest(digest_date)
        existing_papers = existing_digest.papers if existing_digest is not None else []
        remaining_slots = max(0, settings.max_papers_per_digest - len(existing_papers))
        scored_ids, selected_papers = triage_papers(
            stage_model=triage_stage,
            topics=topics_config.topics,
            candidates=unseen_candidates,
            batch_size=settings.triage_batch_size,
            min_relevance_score=settings.min_relevance_score,
            limit=remaining_slots,
            existing_digest_papers=existing_papers,
        )

        new_papers = [
            DigestPaper.from_synthesis(
                paper=selected.paper,
                assessment=selected.assessment,
                synthesis=summarize_paper_abstract(
                    stage_model=summarizer_stage,
                    paper=selected.paper,
                    matched_topics=selected.matched_topics,
                ),
            )
            for selected in selected_papers
        ]

        if dry_run:
            preview_digest = Digest(
                digest_date=digest_date,
                generated_at=now,
                papers=sorted(new_papers, key=DigestPaper.rank_key),
            )
            return write_dry_run_preview_html(
                output_dir=self._output_dir,
                digest=preview_digest,
            )

        scored_candidates = [
            unseen_by_id[paper_id] for paper_id in scored_ids if paper_id in unseen_by_id
        ]
        store.persist_digest_run(
            digest_date=digest_date,
            generated_at=now,
            seen_candidates=[*already_seen_candidates, *scored_candidates],
            new_papers=new_papers,
        )
        rendered_site = self._render_persisted_site(store)
        if rendered_site.index_path is None:
            msg = "Persisted Digest run left SQLite store without an entry page to render."
            raise RuntimeError(msg)
        return rendered_site.index_path

    def render(self) -> list[Path]:
        """Rebuild the latest entry page and all archived Digest HTML pages from SQLite."""
        return self._render_persisted_site(self._open_store(read_only=True)).all_paths()

    def install_schedule(
        self,
        *,
        schedule_time: ScheduleTime = DEFAULT_SCHEDULE_TIME,
    ) -> ScheduleStatus:
        """Generate and load the user-level macOS launchd scheduled job."""
        return install_launchd_schedule(
            workspace_dir=self._workspace_dir,
            env=self._env,
            os_hooks=self._active_os_hooks(),
            schedule_time=schedule_time,
        )

    def schedule_status(self) -> ScheduleStatus:
        """Inspect current launchd installation, daily run time, and loaded state."""
        return inspect_launchd_schedule(os_hooks=self._active_os_hooks())

    def uninstall_schedule(self) -> ScheduleStatus:
        """Unload and remove the user-level macOS launchd scheduled job idempotently."""
        return uninstall_launchd_schedule(os_hooks=self._active_os_hooks())
