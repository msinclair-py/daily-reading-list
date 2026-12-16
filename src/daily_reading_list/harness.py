"""Top-level Harness Runner testing and execution seam."""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path

import httpx
import uvicorn
from fastapi import FastAPI
from pydantic_ai.exceptions import AgentRunError

from daily_reading_list.agents import summarize_paper, triage_papers
from daily_reading_list.config import (
    AlcfAuthenticationError,
    AlcfTokenResolver,
    CurationSettings,
    EnvAuthenticationError,
    ModelProfile,
    ModelResolver,
    ModelsConfig,
    ResolvedStageModel,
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
from daily_reading_list.domain import (
    DateWindow,
    Digest,
    DigestPaper,
    Feedback,
    Paper,
    PaperSynthesis,
    PersonalDigest,
    Profile,
    ProfileStatus,
    SynthesisBasis,
    Topic,
)
from daily_reading_list.full_text import (
    ExtractedFullText,
    PdfSaveContext,
    resolve_paper_full_text,
)
from daily_reading_list.identity import (
    DeduplicatedCandidate,
    PaperIdentity,
    deduplicate_discovered_papers,
)
from daily_reading_list.os_hooks import MacOsHooks, OsHooks
from daily_reading_list.pdf_cache import PdfCache
from daily_reading_list.profiles import (
    ProfileCliError,
    ProfileTopicsReadResult,
    generate_one_time_password,
    hash_password,
    initialize_profile_topics_file,
    load_profile_topics_result,
    prune_legacy_static_html,
    remove_profile_directory,
    validate_profile_handle,
)
from daily_reading_list.renderer import (
    write_dry_run_preview_html,
    write_profile_dry_run_preview_html,
)
from daily_reading_list.scheduler import LaunchdScheduler
from daily_reading_list.sources import build_sources
from daily_reading_list.sources._common import discover_across_topics
from daily_reading_list.sources.arxiv import ArxivSource
from daily_reading_list.sources.europe_pmc import EuropePmcSource
from daily_reading_list.sources.openalex import OpenAlexSource
from daily_reading_list.sources.rss import RssSource, _ParsedFeedEntry
from daily_reading_list.web import build_web_app

ServerRunner = Callable[[FastAPI, str, int], None]
_PERSONAL_DIGEST_CAP = 3


@dataclass(frozen=True)
class ProfileSummaryItem:
    """Administrator CLI summary row for `daily-reading-list profile list`."""

    profile: Profile
    topics_summary: str


@dataclass(frozen=True)
class _CuratedPassOutcome:
    """In-memory result of curating a Shared or Personal Digest pass before persistence."""

    already_seen_candidates: list[DeduplicatedCandidate]
    scored_candidates: list[DeduplicatedCandidate]
    new_papers: list[DigestPaper]
    warnings: list[str]
    watermark_at: datetime


def _topic_query_key(topic: Topic) -> tuple[frozenset[str], frozenset[str]]:
    inc = frozenset(kw.strip().lower() for kw in topic.keywords if kw.strip())
    exc = frozenset(kw.strip().lower() for kw in topic.exclude_keywords if kw.strip())
    return inc, exc


@dataclass
class _RunCurationCache:
    """3-layer per-run cache: unified Source discovery, ExtractedFullText, and privacy-safe synthesis."""

    unified_start: datetime
    now: datetime
    _arxiv_cache: dict[
        tuple[frozenset[str], frozenset[str]],
        tuple[DateWindow, list[tuple[Paper, datetime]]],
    ] = field(default_factory=dict)
    _dated_source_cache: dict[
        tuple[str, frozenset[str], frozenset[str]],
        tuple[DateWindow, list[Paper]],
    ] = field(default_factory=dict)
    _rss_cache: dict[str, list[_ParsedFeedEntry] | Exception] = field(default_factory=dict)
    _full_text_cache: list[tuple[PaperIdentity, ExtractedFullText | None]] = field(
        default_factory=list
    )
    _synthesis_cache: list[
        tuple[PaperIdentity, tuple[tuple[str, str], ...], tuple[SynthesisBasis, PaperSynthesis]]
    ] = field(default_factory=list)

    def discover_for_consumer(
        self,
        *,
        http_client: httpx.Client,
        settings: CurationSettings,
        env: Mapping[str, str],
        topics: Sequence[Topic],
        window: DateWindow,
    ) -> tuple[list[Paper], list[str]]:
        discovered: list[Paper] = []
        warnings: list[str] = []
        succeeded_sources = 0
        limit = settings.per_source_candidate_limit
        fetch_start = min(self.unified_start, window.start)
        fetch_window = DateWindow(start=fetch_start, end=self.now)

        for source in build_sources(
            client=http_client,
            mailto=settings.resolve_mailto(env),
            rss_feeds=settings.rss_feeds,
        ):
            try:
                if isinstance(source, RssSource):
                    feed_key = source.name
                    if feed_key not in self._rss_cache:
                        try:
                            self._rss_cache[feed_key] = source.fetch_parsed_entries()
                        except (httpx.HTTPError, ET.ParseError, ValueError) as exc:
                            self._rss_cache[feed_key] = exc
                    cached_rss = self._rss_cache[feed_key]
                    if isinstance(cached_rss, Exception):
                        raise cached_rss
                    source_papers = source.discover_from_entries(
                        entries=cached_rss,
                        topics=topics,
                        window=window,
                        candidate_limit=limit,
                    )
                elif isinstance(source, ArxivSource):
                    source_papers = self._discover_arxiv(
                        source=source,
                        topics=topics,
                        consumer_window=window,
                        fetch_window=fetch_window,
                        candidate_limit=limit,
                    )
                elif isinstance(source, (OpenAlexSource, EuropePmcSource)):
                    source_papers = self._discover_dated_source(
                        source=source,
                        topics=topics,
                        consumer_window=window,
                        fetch_window=fetch_window,
                        candidate_limit=limit,
                    )
                else:
                    source_papers = source.discover_papers(
                        topics=topics,
                        window=window,
                        candidate_limit=limit,
                    )
            except (httpx.HTTPError, ET.ParseError, ValueError) as exc:
                warnings.append(
                    f"Source {source.name} was unavailable ({summarize_source_failure(exc)}) and was skipped."
                )
                continue
            succeeded_sources += 1
            discovered.extend(source_papers)

        if succeeded_sources == 0:
            msg = "All configured Sources failed during discovery: " + "; ".join(warnings)
            raise TotalSourceOutageError(msg)
        return discovered, warnings

    def _discover_arxiv(
        self,
        *,
        source: ArxivSource,
        topics: Sequence[Topic],
        consumer_window: DateWindow,
        fetch_window: DateWindow,
        candidate_limit: int,
    ) -> list[Paper]:
        def _for_topic(topic: Topic) -> list[Paper]:
            q_key = _topic_query_key(topic)
            cached = self._arxiv_cache.get(q_key)
            if cached is None or cached[0].start > consumer_window.start:
                effective_win = (
                    fetch_window
                    if fetch_window.start <= consumer_window.start
                    else DateWindow(start=consumer_window.start, end=self.now)
                )
                fetched = source.fetch_topic_candidates_with_timestamps(
                    topic=topic,
                    window=effective_win,
                    candidate_limit=candidate_limit,
                )
                stripped = [
                    (p.model_copy(update={"candidate_topics": []}), pub_dt)
                    for p, pub_dt in fetched
                ]
                self._arxiv_cache[q_key] = (effective_win, stripped)
                raw_list = stripped
            else:
                raw_list = cached[1]

            matched: list[Paper] = []
            for base_paper, pub_dt in raw_list:
                if not consumer_window.contains_datetime(pub_dt):
                    continue
                matched.append(base_paper.model_copy(update={"candidate_topics": [topic.name]}))
                if len(matched) >= candidate_limit:
                    break
            return matched

        return discover_across_topics(topics, _for_topic)

    def _discover_dated_source(
        self,
        *,
        source: OpenAlexSource | EuropePmcSource,
        topics: Sequence[Topic],
        consumer_window: DateWindow,
        fetch_window: DateWindow,
        candidate_limit: int,
    ) -> list[Paper]:
        def _for_topic(topic: Topic) -> list[Paper]:
            inc, exc = _topic_query_key(topic)
            q_key = (source.name, inc, exc)
            cached = self._dated_source_cache.get(q_key)
            if cached is None or cached[0].start > consumer_window.start:
                effective_win = (
                    fetch_window
                    if fetch_window.start <= consumer_window.start
                    else DateWindow(start=consumer_window.start, end=self.now)
                )
                fetched = source.fetch_topic_candidates(
                    topic=topic,
                    window=effective_win,
                    candidate_limit=candidate_limit,
                )
                stripped = [p.model_copy(update={"candidate_topics": []}) for p in fetched]
                self._dated_source_cache[q_key] = (effective_win, stripped)
                raw_list = stripped
            else:
                raw_list = cached[1]

            matched: list[Paper] = []
            for base_paper in raw_list:
                if not consumer_window.contains_date(base_paper.published_date):
                    continue
                matched.append(base_paper.model_copy(update={"candidate_topics": [topic.name]}))
                if len(matched) >= candidate_limit:
                    break
            return matched

        return discover_across_topics(topics, _for_topic)

    def resolve_full_text(
        self,
        *,
        client: httpx.Client,
        paper: Paper,
        pdf_save: PdfSaveContext | None,
    ) -> ExtractedFullText | None:
        ident = PaperIdentity.from_paper(paper)
        for cached_ident, cached_ft in self._full_text_cache:
            if ident.overlaps(cached_ident):
                return cached_ft
        extracted = resolve_paper_full_text(client=client, paper=paper, pdf_save=pdf_save)
        self._full_text_cache.append((ident, extracted))
        return extracted

    def resolve_synthesis(
        self,
        *,
        summarizer_stage: ResolvedStageModel,
        paper: Paper,
        matched_topics: Sequence[Topic],
        full_text: ExtractedFullText | None,
    ) -> tuple[SynthesisBasis, PaperSynthesis]:
        ident = PaperIdentity.from_paper(paper)
        canonical_topics = tuple(sorted((t.name, t.intent) for t in matched_topics))
        for cached_ident, cached_topics, cached_result in self._synthesis_cache:
            if cached_topics == canonical_topics and ident.overlaps(cached_ident):
                return cached_result
        result = summarize_paper(
            stage_model=summarizer_stage,
            paper=paper,
            matched_topics=matched_topics,
            full_text=full_text,
        )
        self._synthesis_cache.append((ident, canonical_topics, result))
        return result


def _default_server_runner(app: FastAPI, host: str, port: int) -> None:
    uvicorn.run(app, host=host, port=port)


def _utc_now() -> datetime:
    return datetime.now(tz=UTC)


class HarnessRunner:
    """Top-level execution seam for Digest curation, FastAPI serving, Profiles, and scheduling."""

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
        server_runner: ServerRunner | None = None,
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
        self._server_runner: ServerRunner = server_runner or _default_server_runner
        self.scheduler = LaunchdScheduler(
            workspace_dir=self._workspace_dir,
            env=self._env,
            os_hooks=self._os_hooks,
        )

    @property
    def workspace_dir(self) -> Path:
        return self._workspace_dir

    @property
    def clock(self) -> Callable[[], datetime]:
        return self._clock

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
        self._open_store(read_only=False).record_run_diagnostic(alert.banner)
        self._os_hooks.notify_failure(
            title=alert.notification_title,
            message=alert.notification_message,
        )
        deliver_failure_webhook(
            alert=alert,
            env=self._env,
            http_transport=self._http_transport,
        )

    def run(
        self,
        *,
        days: int | None = None,
        dry_run: bool = False,
        profile: str | None = None,
    ) -> Path:
        if days is not None and days < 1:
            msg = "Lookback window in days must be at least 1."
            raise ValueError(msg)

        target_handle = validate_profile_handle(profile) if profile is not None else None
        topics_config = load_topics_config(self._workspace_dir / "topics.json")
        models_config = load_models_config(self._workspace_dir / "models.json")
        now = self._clock()
        self._active_stage_profile = None

        if target_handle is not None:
            try:
                if dry_run:
                    return self._execute_profile_dry_run(
                        handle=target_handle,
                        topics_config=topics_config,
                        models_config=models_config,
                        now=now,
                        days=days,
                    )
                return self._execute_targeted_profile_run(
                    handle=target_handle,
                    topics_config=topics_config,
                    models_config=models_config,
                    now=now,
                    days=days,
                )
            finally:
                self._active_stage_profile = None

        try:
            return self._execute_global_run(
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

    def _curate_digest_pass(
        self,
        *,
        cache: _RunCurationCache,
        settings: CurationSettings,
        triage_stage: ResolvedStageModel,
        summarizer_stage: ResolvedStageModel,
        topics: Sequence[Topic],
        window: DateWindow,
        last_watermark_timestamp: datetime | None,
        excluded_identity: PaperIdentity,
        existing_papers: Sequence[DigestPaper],
        max_slots: int,
        selection_mode: str,
        feedback_items: Sequence[Feedback],
        dry_run: bool,
    ) -> _CuratedPassOutcome:
        with self._open_http_client() as http_client:
            discovered_papers, run_warnings = cache.discover_for_consumer(
                http_client=http_client,
                settings=settings,
                env=self._env,
                topics=topics,
                window=window,
            )

        deduplicated_candidates = deduplicate_discovered_papers(discovered_papers)
        already_seen_candidates = [
            candidate
            for candidate in deduplicated_candidates
            if candidate.identity.overlaps(excluded_identity)
        ]
        unseen_by_id = {
            candidate.paper.paper_id: candidate
            for candidate in deduplicated_candidates
            if not candidate.identity.overlaps(excluded_identity)
        }
        unseen_candidates = [candidate.paper for candidate in unseen_by_id.values()]

        remaining_slots = max(0, max_slots - len(existing_papers))
        self._active_stage_profile = triage_stage.profile
        scored_ids, selected_papers = triage_papers(
            stage_model=triage_stage,
            topics=topics,
            candidates=unseen_candidates,
            batch_size=settings.triage_batch_size,
            min_relevance_score=settings.min_relevance_score,
            limit=remaining_slots,
            existing_digest_papers=existing_papers,
            selection_mode="personal" if selection_mode == "personal" else "shared",
            feedback_items=feedback_items,
        )

        new_papers: list[DigestPaper] = []
        failed_paper_ids: set[str] = set()
        paper_failure_warnings: list[str] = []
        if selected_papers:
            self._active_stage_profile = summarizer_stage.profile
            pdf_save = None if dry_run else PdfSaveContext(cache=self._pdf_cache, now=cache.now)
            with self._open_http_client() as full_text_client:
                for selected in selected_papers:
                    extracted = cache.resolve_full_text(
                        client=full_text_client,
                        paper=selected.paper,
                        pdf_save=pdf_save,
                    )
                    try:
                        basis, synthesis = cache.resolve_synthesis(
                            summarizer_stage=summarizer_stage,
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

        scored_candidates = [
            unseen_by_id[paper_id]
            for paper_id in scored_ids
            if paper_id in unseen_by_id and paper_id not in failed_paper_ids
        ]
        has_unevaluated_cap_overflow = bool(unseen_candidates) and remaining_slots == 0
        hold_back_watermark = bool(run_warnings) or has_unevaluated_cap_overflow
        watermark_at = (
            (last_watermark_timestamp if last_watermark_timestamp is not None else window.start)
            if hold_back_watermark
            else cache.now
        )
        return _CuratedPassOutcome(
            already_seen_candidates=already_seen_candidates,
            scored_candidates=scored_candidates,
            new_papers=new_papers,
            warnings=run_warnings,
            watermark_at=watermark_at,
        )

    def _compute_unified_fetch_start(
        self,
        *,
        read_store: SqliteDigestStore,
        settings: CurationSettings,
        now: datetime,
        days: int | None,
        base_start: datetime,
    ) -> datetime:
        unified_start = base_start
        digest_date = now.date()
        for prof in read_store.list_profiles(active_only=True):
            topics_res = load_profile_topics_result(self._workspace_dir, prof.handle)
            if topics_res.config is None or not topics_res.config.topics:
                continue
            existing_pd = read_store.find_personal_digest(prof.profile_id, digest_date)
            if existing_pd is not None and len(existing_pd.papers) >= _PERSONAL_DIGEST_CAP:
                continue
            last_ts = read_store.get_latest_personal_digest_timestamp(prof.profile_id)
            prof_win = settings.compute_lookback_window(
                now=now,
                days_override=days,
                last_digest_timestamp=last_ts,
            )
            unified_start = min(unified_start, prof_win.start)
        return unified_start

    def _execute_global_run(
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
        shared_window = settings.compute_lookback_window(
            now=now,
            days_override=days,
            last_digest_timestamp=last_digest_timestamp,
        )
        unified_start = (
            shared_window.start
            if dry_run
            else self._compute_unified_fetch_start(
                read_store=read_store,
                settings=settings,
                now=now,
                days=days,
                base_start=shared_window.start,
            )
        )
        cache = _RunCurationCache(unified_start=unified_start, now=now)

        digest_date = now.date()
        existing_shared = None if dry_run else read_store.find_digest(digest_date)
        existing_shared_papers = existing_shared.papers if existing_shared is not None else []
        shared_outcome = self._curate_digest_pass(
            cache=cache,
            settings=settings,
            triage_stage=triage_stage,
            summarizer_stage=summarizer_stage,
            topics=topics_config.topics,
            window=shared_window,
            last_watermark_timestamp=last_digest_timestamp,
            excluded_identity=read_store.get_seen_identity(),
            existing_papers=existing_shared_papers,
            max_slots=settings.max_papers_per_digest,
            selection_mode="shared",
            feedback_items=(),
            dry_run=dry_run,
        )

        if dry_run:
            preview_digest = Digest(
                digest_date=digest_date,
                generated_at=now,
                papers=sorted(shared_outcome.new_papers, key=DigestPaper.rank_key),
                warnings=shared_outcome.warnings,
            )
            return write_dry_run_preview_html(
                output_dir=self._output_dir,
                digest=preview_digest,
                pdf_cache=self._pdf_cache,
            )

        # 1. Commit the public 12-Paper Shared Digest in its own SQLite transaction first
        write_store = self._open_store(read_only=False)
        write_store.persist_digest_run(
            digest_date=digest_date,
            generated_at=now,
            seen_candidates=[
                *shared_outcome.already_seen_candidates,
                *shared_outcome.scored_candidates,
            ],
            new_papers=shared_outcome.new_papers,
            warnings=shared_outcome.warnings,
            watermark_at=shared_outcome.watermark_at,
        )

        # 2. Iterate independently through active Profiles with fault isolation
        published_shared_identity = write_store.get_published_shared_digest_identity()
        for prof in write_store.list_profiles(active_only=True):
            self._run_isolated_profile_pass(
                write_store=write_store,
                cache=cache,
                profile=prof,
                digest_date=digest_date,
                now=now,
                days=days,
                settings=settings,
                triage_stage=triage_stage,
                summarizer_stage=summarizer_stage,
                published_shared_identity=published_shared_identity,
            )

        self._pdf_cache.prune(
            now=now,
            retention_days=settings.pdf_retention_days,
        )
        prune_legacy_static_html(self._output_dir)
        return write_store.db_path

    def _run_isolated_profile_pass(
        self,
        *,
        write_store: SqliteDigestStore,
        cache: _RunCurationCache,
        profile: Profile,
        digest_date: date,
        now: datetime,
        days: int | None,
        settings: CurationSettings,
        triage_stage: ResolvedStageModel,
        summarizer_stage: ResolvedStageModel,
        published_shared_identity: PaperIdentity,
    ) -> None:
        topics_res: ProfileTopicsReadResult = load_profile_topics_result(
            self._workspace_dir,
            profile.handle,
        )
        if topics_res.config is None:
            write_store.update_profile_curation_status(
                profile_id=profile.profile_id,
                status="config_error",
                error=f"Malformed Personal Topics file (topics.json): {topics_res.error}",
                curated_at=now,
            )
            return

        prof_topics = topics_res.config.to_domain_topics()
        if not prof_topics:
            write_store.update_profile_curation_status(
                profile_id=profile.profile_id,
                status="skipped_empty_topics",
                error=None,
                curated_at=now,
            )
            return

        existing_pd = write_store.find_personal_digest(profile.profile_id, digest_date)
        existing_papers = existing_pd.papers if existing_pd is not None else []
        if len(existing_papers) >= _PERSONAL_DIGEST_CAP:
            return

        fingerprint = topics_res.config.canonical_fingerprint()
        last_ts = write_store.get_latest_personal_digest_timestamp(profile.profile_id)
        prof_window = settings.compute_lookback_window(
            now=now,
            days_override=days,
            last_digest_timestamp=last_ts,
        )

        delivered_identity = write_store.get_delivered_personal_digest_identity(profile.profile_id)
        scoped_seen_identity = write_store.get_profile_seen_identity(
            profile_id=profile.profile_id,
            topics_fingerprint=fingerprint,
        )
        excluded_for_triage = published_shared_identity.union(delivered_identity).union(
            scoped_seen_identity
        )
        feedback_items = write_store.list_feedback(profile.profile_id)

        try:
            outcome = self._curate_digest_pass(
                cache=cache,
                settings=settings,
                triage_stage=triage_stage,
                summarizer_stage=summarizer_stage,
                topics=prof_topics,
                window=prof_window,
                last_watermark_timestamp=last_ts,
                excluded_identity=excluded_for_triage,
                existing_papers=existing_papers,
                max_slots=_PERSONAL_DIGEST_CAP,
                selection_mode="personal",
                feedback_items=feedback_items,
                dry_run=False,
            )
        except (
            AlcfAuthenticationError,
            EnvAuthenticationError,
            TotalSourceOutageError,
        ):
            raise
        except (
            TotalSummarizationOutageError,
            AgentRunError,
            httpx.HTTPError,
            TimeoutError,
            ConnectionError,
        ) as exc:
            if is_model_authentication_error(exc):
                raise
            write_store.update_profile_curation_status(
                profile_id=profile.profile_id,
                status="error",
                error=f"Personal Digest curation failed ({summarize_failure_detail(exc)}).",
                curated_at=now,
            )
            return

        # Persist evaluated candidates (excluding published Shared Digest hits that were never part
        # of this Profile's own evaluated cache, or safely caching non-failed evaluated candidates)
        write_store.persist_personal_digest_run(
            profile_id=profile.profile_id,
            digest_date=digest_date,
            generated_at=now,
            topics_fingerprint=fingerprint,
            seen_candidates=outcome.scored_candidates,
            new_papers=outcome.new_papers,
            warnings=outcome.warnings,
            watermark_at=outcome.watermark_at,
        )

    def _execute_targeted_profile_run(
        self,
        *,
        handle: str,
        topics_config: TopicsConfig,
        models_config: ModelsConfig,
        now: datetime,
        days: int | None,
    ) -> Path:
        read_store = self._open_store(read_only=True)
        prof = read_store.find_profile_by_handle(handle)
        if prof is None:
            msg = f"Profile '{handle}' was not found."
            raise ProfileCliError(msg)
        if prof.status != "active":
            msg = (
                f"Profile '{handle}' is currently disabled. Enable it with "
                f"'daily-reading-list profile enable {handle}' or pass --dry-run."
            )
            raise ProfileCliError(msg)

        topics_res = load_profile_topics_result(self._workspace_dir, handle)
        if topics_res.config is None:
            msg = f"Profile '{handle}' has malformed topics.json: {topics_res.error}"
            raise ProfileCliError(msg)
        prof_topics = topics_res.config.to_domain_topics()
        if not prof_topics:
            msg = (
                f"Profile '{handle}' has 0 configured Topics; configure at least 1 Topic "
                "under /profile/topics before running curation."
            )
            raise ProfileCliError(msg)

        digest_date = now.date()
        if read_store.find_digest(digest_date) is None:
            msg = (
                f"Today's Shared Digest ({digest_date.isoformat()}) does not exist yet. "
                "Run 'daily-reading-list run' first, or preview with "
                f"'daily-reading-list run --dry-run --profile {handle}'."
            )
            raise ProfileCliError(msg)

        triage_stage, summarizer_stage = models_config.resolve_stage_models(
            env=self._env,
            model_resolver=self._model_resolver,
            alcf_token_resolver=self._alcf_token_resolver,
        )
        settings = topics_config.settings
        existing_pd = read_store.find_personal_digest(prof.profile_id, digest_date)
        existing_papers = existing_pd.papers if existing_pd is not None else []
        if len(existing_papers) >= _PERSONAL_DIGEST_CAP:
            prune_legacy_static_html(self._output_dir)
            return read_store.db_path

        fingerprint = topics_res.config.canonical_fingerprint()
        last_ts = read_store.get_latest_personal_digest_timestamp(prof.profile_id)
        prof_window = settings.compute_lookback_window(
            now=now,
            days_override=days,
            last_digest_timestamp=last_ts,
        )
        cache = _RunCurationCache(unified_start=prof_window.start, now=now)
        excluded = (
            read_store.get_published_shared_digest_identity()
            .union(read_store.get_delivered_personal_digest_identity(prof.profile_id))
            .union(
                read_store.get_profile_seen_identity(
                    profile_id=prof.profile_id,
                    topics_fingerprint=fingerprint,
                )
            )
        )
        feedback_items = read_store.list_feedback(prof.profile_id)
        write_store = self._open_store(read_only=False)
        try:
            outcome = self._curate_digest_pass(
                cache=cache,
                settings=settings,
                triage_stage=triage_stage,
                summarizer_stage=summarizer_stage,
                topics=prof_topics,
                window=prof_window,
                last_watermark_timestamp=last_ts,
                excluded_identity=excluded,
                existing_papers=existing_papers,
                max_slots=_PERSONAL_DIGEST_CAP,
                selection_mode="personal",
                feedback_items=feedback_items,
                dry_run=False,
            )
        except (
            TotalSourceOutageError,
            TotalSummarizationOutageError,
            AgentRunError,
            AlcfAuthenticationError,
            EnvAuthenticationError,
            httpx.HTTPError,
            TimeoutError,
            ConnectionError,
        ) as exc:
            write_store.update_profile_curation_status(
                profile_id=prof.profile_id,
                status="error",
                error=f"Personal Digest curation failed ({summarize_failure_detail(exc)}).",
                curated_at=now,
            )
            raise ProfileCliError(
                f"Personal Digest curation failed for '{handle}': {summarize_failure_detail(exc)}"
            ) from exc

        write_store.persist_personal_digest_run(
            profile_id=prof.profile_id,
            digest_date=digest_date,
            generated_at=now,
            topics_fingerprint=fingerprint,
            seen_candidates=outcome.scored_candidates,
            new_papers=outcome.new_papers,
            warnings=outcome.warnings,
            watermark_at=outcome.watermark_at,
        )
        prune_legacy_static_html(self._output_dir)
        return write_store.db_path

    def _execute_profile_dry_run(
        self,
        *,
        handle: str,
        topics_config: TopicsConfig,
        models_config: ModelsConfig,
        now: datetime,
        days: int | None,
    ) -> Path:
        read_store = self._open_store(read_only=True)
        prof = read_store.find_profile_by_handle(handle)
        if prof is None:
            msg = f"Profile '{handle}' was not found."
            raise ProfileCliError(msg)

        topics_res = load_profile_topics_result(self._workspace_dir, handle)
        if topics_res.config is None:
            msg = f"Profile '{handle}' has malformed topics.json: {topics_res.error}"
            raise ProfileCliError(msg)

        settings = topics_config.settings
        digest_date = now.date()
        persisted_today_shared = read_store.find_digest(digest_date)
        prof_topics = topics_res.config.to_domain_topics()
        feedback_items = read_store.list_feedback(prof.profile_id)

        last_prof_ts = read_store.get_latest_personal_digest_timestamp(prof.profile_id)
        prof_window = settings.compute_lookback_window(
            now=now,
            days_override=days,
            last_digest_timestamp=last_prof_ts,
        )

        need_llm = (persisted_today_shared is None) or bool(prof_topics)
        triage_stage: ResolvedStageModel | None = None
        summarizer_stage: ResolvedStageModel | None = None
        if need_llm:
            triage_stage, summarizer_stage = models_config.resolve_stage_models(
                env=self._env,
                model_resolver=self._model_resolver,
                alcf_token_resolver=self._alcf_token_resolver,
            )

        last_shared_ts = read_store.get_latest_digest_timestamp()
        shared_window = settings.compute_lookback_window(
            now=now,
            days_override=days,
            last_digest_timestamp=last_shared_ts,
        )
        unified_start = (
            min(shared_window.start, prof_window.start)
            if (persisted_today_shared is None and prof_topics)
            else (shared_window.start if persisted_today_shared is None else prof_window.start)
        )
        cache = _RunCurationCache(unified_start=unified_start, now=now)

        if persisted_today_shared is not None:
            shared_digest = persisted_today_shared
            reused_persisted_shared = True
            shared_exclusion = read_store.get_published_shared_digest_identity()
        else:
            assert triage_stage is not None and summarizer_stage is not None
            shared_outcome = self._curate_digest_pass(
                cache=cache,
                settings=settings,
                triage_stage=triage_stage,
                summarizer_stage=summarizer_stage,
                topics=topics_config.topics,
                window=shared_window,
                last_watermark_timestamp=last_shared_ts,
                excluded_identity=read_store.get_seen_identity(),
                existing_papers=(),
                max_slots=settings.max_papers_per_digest,
                selection_mode="shared",
                feedback_items=(),
                dry_run=True,
            )
            shared_digest = Digest(
                digest_date=digest_date,
                generated_at=now,
                papers=sorted(shared_outcome.new_papers, key=DigestPaper.rank_key),
                warnings=shared_outcome.warnings,
            )
            reused_persisted_shared = False
            ephemeral_keys: set[str] = set()
            for entry in shared_digest.papers:
                ephemeral_keys.update(PaperIdentity.from_paper(entry.paper).keys)
            shared_exclusion = read_store.get_published_shared_digest_identity().union(
                PaperIdentity(frozenset(ephemeral_keys))
            )

        preview_personal: PersonalDigest | None = None
        if prof_topics:
            assert triage_stage is not None and summarizer_stage is not None
            fingerprint = topics_res.config.canonical_fingerprint()
            excluded = shared_exclusion.union(
                read_store.get_delivered_personal_digest_identity(prof.profile_id)
            ).union(
                read_store.get_profile_seen_identity(
                    profile_id=prof.profile_id,
                    topics_fingerprint=fingerprint,
                )
            )
            prof_outcome = self._curate_digest_pass(
                cache=cache,
                settings=settings,
                triage_stage=triage_stage,
                summarizer_stage=summarizer_stage,
                topics=prof_topics,
                window=prof_window,
                last_watermark_timestamp=last_prof_ts,
                excluded_identity=excluded,
                existing_papers=(),
                max_slots=_PERSONAL_DIGEST_CAP,
                selection_mode="personal",
                feedback_items=feedback_items,
                dry_run=True,
            )
            preview_personal = PersonalDigest(
                profile_id=prof.profile_id,
                digest_date=digest_date,
                generated_at=now,
                papers=sorted(prof_outcome.new_papers, key=DigestPaper.rank_key),
                warnings=prof_outcome.warnings,
                topics_fingerprint=fingerprint,
                watermark_at=prof_outcome.watermark_at,
            )

        return write_profile_dry_run_preview_html(
            output_dir=self._output_dir,
            profile=prof,
            personal_digest=preview_personal,
            shared_digest=shared_digest,
            topics_result=topics_res,
            feedback_items=feedback_items,
            reused_persisted_shared=reused_persisted_shared,
            pdf_cache=self._pdf_cache,
        )

    def create_web_app(self) -> FastAPI:
        """Create the FastAPI ASGI web application sharing this runner's workspace and clock."""
        return build_web_app(self)

    def serve(self, *, host: str = "127.0.0.1", port: int = 8000) -> None:
        """Prune legacy pre-cutover static HTML and run the FastAPI reader service."""
        if not (1 <= port <= 65535):
            msg = f"Invalid port {port}: must be between 1 and 65535."
            raise ProfileCliError(msg)
        db_path = self._workspace_dir / "data" / "digests.sqlite3"
        if db_path.is_file():
            self._open_store(read_only=False)
        prune_legacy_static_html(self._output_dir)
        app = self.create_web_app()
        self._server_runner(app, host, port)

    def create_profile(
        self,
        handle: str,
        *,
        display_name: str | None = None,
    ) -> tuple[Profile, str]:
        clean_handle = validate_profile_handle(handle)
        resolved_name = (
            display_name.strip()
            if display_name is not None and display_name.strip()
            else clean_handle
        )
        initial_password = generate_one_time_password()
        store = self._open_store(read_only=False)
        try:
            profile = store.create_profile(
                handle=clean_handle,
                display_name=resolved_name,
                password_hash=hash_password(initial_password),
                created_at=self._clock(),
            )
        except ValueError as exc:
            raise ProfileCliError(str(exc)) from exc
        initialize_profile_topics_file(self._workspace_dir, clean_handle)
        return profile, initial_password

    def list_profiles(self) -> list[ProfileSummaryItem]:
        profiles = self._open_store(read_only=True).list_profiles()
        summaries: list[ProfileSummaryItem] = []
        for profile in profiles:
            topics_res = load_profile_topics_result(self._workspace_dir, profile.handle)
            topics_summary = (
                str(len(topics_res.config.topics))
                if topics_res.config is not None
                else "invalid"
            )
            summaries.append(ProfileSummaryItem(profile=profile, topics_summary=topics_summary))
        return summaries

    def reset_profile_password(self, handle: str) -> tuple[Profile, str]:
        clean_handle = validate_profile_handle(handle)
        new_password = generate_one_time_password()
        store = self._open_store(read_only=False)
        try:
            profile = store.reset_profile_password(
                handle=clean_handle,
                password_hash=hash_password(new_password),
            )
        except KeyError as exc:
            msg = f"Profile '{clean_handle}' was not found."
            raise ProfileCliError(msg) from exc
        return profile, new_password

    def set_profile_status(self, handle: str, *, status: ProfileStatus) -> Profile:
        clean_handle = validate_profile_handle(handle)
        store = self._open_store(read_only=False)
        try:
            return store.set_profile_status(handle=clean_handle, status=status)
        except KeyError as exc:
            msg = f"Profile '{clean_handle}' was not found."
            raise ProfileCliError(msg) from exc

    def delete_profile(self, handle: str) -> None:
        clean_handle = validate_profile_handle(handle)
        store = self._open_store(read_only=False)
        try:
            store.delete_profile(handle=clean_handle)
        except KeyError as exc:
            msg = f"Profile '{clean_handle}' was not found."
            raise ProfileCliError(msg) from exc
        remove_profile_directory(self._workspace_dir, clean_handle)
