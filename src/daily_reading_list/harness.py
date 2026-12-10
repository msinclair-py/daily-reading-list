"""Top-level Harness Runner testing and execution seam."""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path

import httpx
from pydantic_ai.exceptions import (
    AgentRunError,
    ModelAuthenticationError,
    ModelHTTPError,
)

from daily_reading_list.agents import summarize_paper, triage_papers
from daily_reading_list.config import (
    AlcfAuthenticationError,
    AlcfGlobusAuthConfig,
    AlcfTokenResolver,
    EnvAuthConfig,
    EnvAuthenticationError,
    ModelProfile,
    ModelResolver,
    ModelsConfig,
    TopicsConfig,
    build_default_model,
    load_models_config,
    load_topics_config,
)
from daily_reading_list.digest_store import SqliteDigestStore
from daily_reading_list.domain import Digest, DigestPaper, Paper
from daily_reading_list.full_text import (
    ExtractedFullText,
    PdfSaveContext,
    resolve_paper_full_text,
)
from daily_reading_list.identity import deduplicate_discovered_papers
from daily_reading_list.pdf_cache import PdfCache
from daily_reading_list.renderer import (
    DiagnosticFailureBanner,
    RenderedDigestSite,
    write_digest_site,
    write_dry_run_preview_html,
    write_failure_entry_page,
)
from daily_reading_list.scheduler import LaunchctlOsHooks, LaunchdScheduler, OsHooks
from daily_reading_list.sources import build_sources


def _utc_now() -> datetime:
    return datetime.now(tz=UTC)


def _summarize_source_failure(exc: BaseException) -> str:
    if isinstance(exc, httpx.HTTPStatusError):
        return f"HTTP {exc.response.status_code}"
    if isinstance(exc, httpx.TimeoutException):
        return "request timed out"
    detail = str(exc).strip().splitlines()[0] if str(exc).strip() else type(exc).__name__
    return detail


def _is_model_authentication_error(exc: BaseException) -> bool:
    if isinstance(exc, (AlcfAuthenticationError, ModelAuthenticationError)):
        return True
    return isinstance(exc, ModelHTTPError) and exc.status_code in (401, 403)


class _TotalSourceOutageError(RuntimeError):
    """Raised when every configured scholarly Source fails during discovery."""


class _TotalSummarizationOutageError(RuntimeError):
    """Raised when Triage selected Papers but every selected Paper failed summarization."""


def _summarize_paper_failure(exc: BaseException) -> str:
    detail = str(exc).strip().splitlines()[0] if str(exc).strip() else type(exc).__name__
    return detail


def _classify_run_failure(
    exc: BaseException,
    *,
    failed_at: datetime,
    models_config: ModelsConfig,
    failing_profile: ModelProfile | None = None,
) -> tuple[DiagnosticFailureBanner, str, str]:
    if isinstance(exc, AlcfAuthenticationError):
        heading = (
            "Authentication Failed: ALCF Globus Session Expired"
            if exc.session_expired
            else "Authentication Failed: ALCF Globus Token Error"
        )
        summary = (
            f"30-day ALCF Globus refresh session expired for service '{exc.service}'. ({exc})"
            if exc.session_expired
            else str(exc)
        )
        remediation = (
            f"Run `{exc.remediation_command}` in an interactive terminal to authenticate, "
            "then re-run `uv run daily-reading-list run`."
        )
        return (
            DiagnosticFailureBanner(
                failed_at=failed_at,
                heading=heading,
                summary=summary,
                remediation=remediation,
            ),
            "Daily Reading List: ALCF Auth Failed",
            f"ALCF Globus authentication failed for '{exc.service}'. Run `{exc.remediation_command}`.",
        )

    if isinstance(exc, EnvAuthenticationError):
        return (
            DiagnosticFailureBanner(
                failed_at=failed_at,
                heading="Authentication Failed: Missing Environment Credential",
                summary=str(exc),
                remediation=(
                    f"Export `{exc.env_var}` for model profile `{exc.profile_label}` "
                    "(or update `models.json`), then re-run `uv run daily-reading-list run`."
                ),
            ),
            "Daily Reading List: Auth Failed",
            f"Missing environment variable `{exc.env_var}`. Set `{exc.env_var}` and re-run.",
        )

    if _is_model_authentication_error(exc):
        candidate_profiles: tuple[ModelProfile, ...] = (
            (failing_profile,)
            if failing_profile is not None
            else (
                models_config.profiles[
                    models_config.triage_profile or models_config.active_profile
                ],
                models_config.profiles[
                    models_config.summarizer_profile or models_config.active_profile
                ],
            )
        )
        remediation = (
            "Verify model endpoint credentials in `models.json`, "
            "then re-run `uv run daily-reading-list run`."
        )
        notif_msg = "Model endpoint rejected credentials. Verify `models.json` and re-run."
        for profile in candidate_profiles:
            auth = profile.auth
            if isinstance(auth, AlcfGlobusAuthConfig):
                cmd = f"alcf-tokens login {auth.service}"
                remediation = (
                    f"Run `{cmd}` to refresh ALCF Globus credentials, "
                    "then re-run `uv run daily-reading-list run`."
                )
                notif_msg = f"Model endpoint rejected credentials. Run `{cmd}` and re-run."
                break
            if isinstance(auth, EnvAuthConfig):
                remediation = (
                    f"Verify environment variable `{auth.env_var}` and `models.json`, "
                    "then re-run `uv run daily-reading-list run`."
                )
                notif_msg = (
                    f"Model endpoint rejected `{auth.env_var}`. Verify credentials and re-run."
                )
                break
        return (
            DiagnosticFailureBanner(
                failed_at=failed_at,
                heading="Authentication Failed: Model Endpoint Rejected Credentials",
                summary=str(exc),
                remediation=remediation,
            ),
            "Daily Reading List: Auth Failed",
            notif_msg,
        )

    if isinstance(exc, _TotalSourceOutageError):
        return (
            DiagnosticFailureBanner(
                failed_at=failed_at,
                heading="Daily Digest Run Failed: All Sources Unavailable",
                summary=str(exc),
                remediation=(
                    "Check network connectivity and scholarly Source availability, "
                    "then re-run `uv run daily-reading-list run`."
                ),
            ),
            "Daily Reading List: Source Outage",
            "All scholarly Sources failed during discovery. Check network connectivity and re-run.",
        )

    return (
        DiagnosticFailureBanner(
            failed_at=failed_at,
            heading="Daily Digest Run Failed: Model Stage Outage",
            summary=str(exc),
            remediation=(
                "Verify model endpoint health and `models.json` configuration, "
                "then re-run `uv run daily-reading-list run`."
            ),
        ),
        "Daily Reading List: Run Failed",
        "Model synthesis failed before a Digest could be published. Check endpoint health and re-run.",
    )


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
        self._os_hooks = os_hooks
        self.scheduler = LaunchdScheduler(
            workspace_dir=self._workspace_dir,
            env=self._env,
            os_hooks=os_hooks,
        )

    def _active_os_hooks(self) -> OsHooks:
        if self._os_hooks is None:
            self._os_hooks = LaunchctlOsHooks(env=self._env)
        return self._os_hooks

    @property
    def _output_dir(self) -> Path:
        return self._workspace_dir / "output"

    @property
    def _pdf_cache(self) -> PdfCache:
        return PdfCache(self._workspace_dir / "data" / "pdfs")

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
        banner, notif_title, notif_message = _classify_run_failure(
            exc,
            failed_at=failed_at,
            models_config=models_config,
            failing_profile=failing_profile,
        )
        persisted_digests = self._open_store(read_only=True).list_digests()
        write_failure_entry_page(
            output_dir=self._output_dir,
            digests=persisted_digests,
            failure_banner=banner,
            pdf_cache=self._pdf_cache,
        )
        self._active_os_hooks().notify_failure(
            title=notif_title,
            message=notif_message,
        )

    def run(self, *, days: int | None = None, dry_run: bool = False) -> Path:
        if days is not None and days < 1:
            msg = "Lookback window in days must be at least 1."
            raise ValueError(msg)

        topics_config = load_topics_config(self._workspace_dir / "topics.json")
        models_config = load_models_config(self._workspace_dir / "models.json")
        now = self._clock()
        stage_tracker: list[ModelProfile] = []
        try:
            return self._execute_run(
                topics_config=topics_config,
                models_config=models_config,
                now=now,
                days=days,
                dry_run=dry_run,
                stage_tracker=stage_tracker,
            )
        except (
            AlcfAuthenticationError,
            EnvAuthenticationError,
            _TotalSourceOutageError,
            _TotalSummarizationOutageError,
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
                    failing_profile=stage_tracker[-1] if stage_tracker else None,
                )
            raise

    def _execute_run(
        self,
        *,
        topics_config: TopicsConfig,
        models_config: ModelsConfig,
        now: datetime,
        days: int | None,
        dry_run: bool,
        stage_tracker: list[ModelProfile],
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
                mailto=settings.mailto,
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
                        f"Source {source.name} was unavailable ({_summarize_source_failure(exc)}) and was skipped."
                    )
                    continue
                succeeded_sources += 1
                discovered_papers.extend(source_papers)

        if succeeded_sources == 0:
            msg = "All configured Sources failed during discovery: " + "; ".join(run_warnings)
            raise _TotalSourceOutageError(msg)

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
        stage_tracker.append(triage_stage.profile)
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
            stage_tracker.append(summarizer_stage.profile)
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
                        if _is_model_authentication_error(exc):
                            raise
                        failed_paper_ids.add(selected.paper.paper_id)
                        warning_msg = (
                            f'Paper "{selected.paper.title}" ({selected.paper.paper_id}) failed '
                            f"summarization ({_summarize_paper_failure(exc)}) and will be retried "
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
                raise _TotalSummarizationOutageError(msg)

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
        watermark_at = (
            (last_digest_timestamp if last_digest_timestamp is not None else window.start)
            if run_warnings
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
