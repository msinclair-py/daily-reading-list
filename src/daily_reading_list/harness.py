"""Top-level Harness Runner testing and execution seam."""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path

import httpx
from pydantic_ai.exceptions import AgentRunError

from daily_reading_list.agents import summarize_paper, triage_papers
from daily_reading_list.config import (
    AlcfAuthenticationError,
    AlcfTokenResolver,
    EnvAuthenticationError,
    ModelProfile,
    ModelResolver,
    ModelsConfig,
    TopicsConfig,
    build_default_model,
    load_models_config,
    load_topics_config,
)
from daily_reading_list.diagnostics import (
    TotalSourceOutageError,
    TotalSummarizationOutageError,
    classify_run_failure,
    deliver_failure_webhook,
    is_model_authentication_error,
    summarize_failure_detail,
    summarize_source_failure,
)
from daily_reading_list.digest_store import SqliteDigestStore
from daily_reading_list.domain import Digest, DigestPaper, Paper
from daily_reading_list.full_text import (
    ExtractedFullText,
    PdfSaveContext,
    resolve_paper_full_text,
)
from daily_reading_list.identity import deduplicate_discovered_papers
from daily_reading_list.os_hooks import MacOsHooks, OsHooks
from daily_reading_list.pdf_cache import PdfCache
from daily_reading_list.renderer import (
    RenderedDigestSite,
    write_digest_site,
    write_dry_run_preview_html,
    write_failure_entry_page,
)
from daily_reading_list.scheduler import LaunchdScheduler
from daily_reading_list.sources import build_sources


def _utc_now() -> datetime:
    return datetime.now(tz=UTC)


class HarnessRunner:
    """Top-level execution seam for Digest curation, HTML rendering, and launchd scheduling."""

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
        self._active_stage_profile: ModelProfile | None = None
        self._os_hooks: OsHooks = (
            os_hooks if os_hooks is not None else MacOsHooks(env=self._env)
        )
        self.scheduler = LaunchdScheduler(
            workspace_dir=self._workspace_dir,
            env=self._env,
            os_hooks=self._os_hooks,
        )

    @property
    def _output_dir(self) -> Path:
        return self._workspace_dir / "output"

    @property
    def _pdf_cache(self) -> PdfCache:
        return PdfCache(self._output_dir / "pdfs")

    def _open_store(self, *, read_only: bool = False) -> SqliteDigestStore:
        return SqliteDigestStore(
            self._workspace_dir / "data" / "digests.sqlite3",
            read_only=read_only,
        )

    def _open_http_client(self) -> httpx.Client:
        return httpx.Client(
            transport=self._http_transport,
            headers={"User-Agent": "daily-reading-list/0.1.0"},
            timeout=30.0,
        )

    def _render_persisted_site(self, store: SqliteDigestStore) -> RenderedDigestSite:
        return write_digest_site(
            output_dir=self._output_dir,
            digests=store.list_digests(),
            pdf_cache=self._pdf_cache,
        )

    def _surface_run_failure(
        self,
        exc: BaseException,
        *,
        failed_at: datetime,
        models_config: ModelsConfig,
        failing_profile: ModelProfile | None = None,
    ) -> None:
        alert = classify_run_failure(
            exc,
            failed_at=failed_at,
            models_config=models_config,
            failing_profile=failing_profile,
        )
        persisted_digests = self._open_store(read_only=True).list_digests()
        write_failure_entry_page(
            output_dir=self._output_dir,
            digests=persisted_digests,
            failure_banner=alert.banner,
            pdf_cache=self._pdf_cache,
        )
        self._os_hooks.notify_failure(
            title=alert.notification_title,
            message=alert.notification_message,
        )
        deliver_failure_webhook(
            alert=alert,
            env=self._env,
            http_transport=self._http_transport,
        )

    def run(self, *, days: int | None = None, dry_run: bool = False) -> Path:
        if days is not None and days < 1:
            msg = "Lookback window in days must be at least 1."
            raise ValueError(msg)

        topics_config = load_topics_config(self._workspace_dir / "topics.json")
        models_config = load_models_config(self._workspace_dir / "models.json")
        now = self._clock()
        self._active_stage_profile = None
        try:
            return self._execute_run(
                topics_config=topics_config,
                models_config=models_config,
                now=now,
                days=days,
                dry_run=dry_run,
            )
        except (
            AlcfAuthenticationError,
            EnvAuthenticationError,
            TotalSourceOutageError,
            TotalSummarizationOutageError,
            AgentRunError,
            httpx.HTTPError,
            TimeoutError,
            ConnectionError,
        ) as exc:
            if not dry_run:
                self._surface_run_failure(
                    exc,
                    failed_at=now,
                    models_config=models_config,
                    failing_profile=self._active_stage_profile,
                )
            raise
        finally:
            self._active_stage_profile = None

    def _execute_run(
        self,
        *,
        topics_config: TopicsConfig,
        models_config: ModelsConfig,
        now: datetime,
        days: int | None,
        dry_run: bool,
    ) -> Path:
        triage_stage, summarizer_stage = models_config.resolve_stage_models(
            env=self._env,
            model_resolver=self._model_resolver,
            alcf_token_resolver=self._alcf_token_resolver,
        )

        settings = topics_config.settings
        read_store = self._open_store(read_only=True)
        last_digest_timestamp = read_store.get_latest_digest_timestamp()
        window = settings.compute_lookback_window(
            now=now,
            days_override=days,
            last_digest_timestamp=last_digest_timestamp,
        )

        discovered_papers: list[Paper] = []
        run_warnings: list[str] = []
        succeeded_sources = 0
        with self._open_http_client() as http_client:
            for source in build_sources(
                client=http_client,
                mailto=settings.resolve_mailto(self._env),
                rss_feeds=settings.rss_feeds,
            ):
                try:
                    source_papers = source.discover_papers(
                        topics=topics_config.topics,
                        window=window,
                        candidate_limit=settings.per_source_candidate_limit,
                    )
                except (httpx.HTTPError, ET.ParseError, ValueError) as exc:
                    run_warnings.append(
                        f"Source {source.name} was unavailable ({summarize_source_failure(exc)}) and was skipped."
                    )
                    continue
                succeeded_sources += 1
                discovered_papers.extend(source_papers)

        if succeeded_sources == 0:
            msg = "All configured Sources failed during discovery: " + "; ".join(run_warnings)
            raise TotalSourceOutageError(msg)

        deduplicated_candidates = deduplicate_discovered_papers(discovered_papers)
        seen_identity = read_store.get_seen_identity()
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
        existing_digest = None if dry_run else read_store.find_digest(digest_date)
        existing_papers = existing_digest.papers if existing_digest is not None else []
        remaining_slots = max(0, settings.max_papers_per_digest - len(existing_papers))
        self._active_stage_profile = triage_stage.profile
        scored_ids, selected_papers = triage_papers(
            stage_model=triage_stage,
            topics=topics_config.topics,
            candidates=unseen_candidates,
            batch_size=settings.triage_batch_size,
            min_relevance_score=settings.min_relevance_score,
            limit=remaining_slots,
            existing_digest_papers=existing_papers,
        )

        new_papers: list[DigestPaper] = []
        failed_paper_ids: set[str] = set()
        paper_failure_warnings: list[str] = []
        if selected_papers:
            self._active_stage_profile = summarizer_stage.profile
            pdf_save = None if dry_run else PdfSaveContext(cache=self._pdf_cache, now=now)
            with self._open_http_client() as full_text_client:
                for selected in selected_papers:
                    extracted: ExtractedFullText | None = resolve_paper_full_text(
                        client=full_text_client,
                        paper=selected.paper,
                        pdf_save=pdf_save,
                    )
                    try:
                        basis, synthesis = summarize_paper(
                            stage_model=summarizer_stage,
                            paper=selected.paper,
                            matched_topics=selected.matched_topics,
                            full_text=extracted,
                        )
                    except (
                        AgentRunError,
                        AlcfAuthenticationError,
                        httpx.HTTPError,
                        TimeoutError,
                        ConnectionError,
                    ) as exc:
                        if is_model_authentication_error(exc):
                            raise
                        failed_paper_ids.add(selected.paper.paper_id)
                        warning_msg = (
                            f'Paper "{selected.paper.title}" ({selected.paper.paper_id}) failed '
                            f"summarization ({summarize_failure_detail(exc)}) and will be retried "
                            "on the next run."
                        )
                        paper_failure_warnings.append(warning_msg)
                        run_warnings.append(warning_msg)
                        continue
                    new_papers.append(
                        DigestPaper.from_synthesis(
                            paper=selected.paper,
                            assessment=selected.assessment,
                            synthesis_basis=basis,
                            synthesis=synthesis,
                        )
                    )

            if not new_papers and not existing_papers:
                msg = "All selected Papers failed summarization: " + "; ".join(
                    paper_failure_warnings
                )
                raise TotalSummarizationOutageError(msg)

        if dry_run:
            preview_digest = Digest(
                digest_date=digest_date,
                generated_at=now,
                papers=sorted(new_papers, key=DigestPaper.rank_key),
                warnings=run_warnings,
            )
            return write_dry_run_preview_html(
                output_dir=self._output_dir,
                digest=preview_digest,
                pdf_cache=self._pdf_cache,
            )

        scored_candidates = [
            unseen_by_id[paper_id]
            for paper_id in scored_ids
            if paper_id in unseen_by_id and paper_id not in failed_paper_ids
        ]
        has_unevaluated_cap_overflow = bool(unseen_candidates) and remaining_slots == 0
        hold_back_watermark = bool(run_warnings) or has_unevaluated_cap_overflow
        watermark_at = (
            (last_digest_timestamp if last_digest_timestamp is not None else window.start)
            if hold_back_watermark
            else now
        )
        write_store = self._open_store(read_only=False)
        write_store.persist_digest_run(
            digest_date=digest_date,
            generated_at=now,
            seen_candidates=[*already_seen_candidates, *scored_candidates],
            new_papers=new_papers,
            warnings=run_warnings,
            watermark_at=watermark_at,
        )
        self._pdf_cache.prune(
            now=now,
            retention_days=settings.pdf_retention_days,
        )
        rendered_site = self._render_persisted_site(write_store)
        if rendered_site.index_path is None:
            msg = "Persisted Digest run left SQLite store without an entry page to render."
            raise RuntimeError(msg)
        return rendered_site.index_path

    def render(self) -> list[Path]:
        """Rebuild the latest entry page and all archived Digest HTML pages from SQLite."""
        return self._render_persisted_site(self._open_store(read_only=True)).all_paths()
