"""Jinja2 desert flip-card Digest renderer for live FastAPI routes and standalone dry-run previews."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.parse import quote

from jinja2 import Environment, PackageLoader, select_autoescape

from daily_reading_list.domain import (
    DiagnosticFailureBanner,
    Digest,
    DigestPaper,
    ExtendedSummary,
    Feedback,
    FeedbackSentiment,
    LayoutPreference,
    OriginDigestKind,
    PersonalDigest,
    Profile,
)
from daily_reading_list.identity import PaperIdentity
from daily_reading_list.pdf_cache import PdfCache
from daily_reading_list.personal_digest_store import feedback_sentiment_for_paper
from daily_reading_list.profiles import ProfileTopicsReadResult


@lru_cache(maxsize=1)
def get_jinja_env() -> Environment:
    return Environment(
        loader=PackageLoader("daily_reading_list", "templates"),
        autoescape=select_autoescape(["html", "xml"]),
        trim_blocks=True,
        lstrip_blocks=True,
    )


def format_utc_timestamp(moment: datetime) -> str:
    utc_moment = (
        moment.replace(tzinfo=UTC)
        if moment.tzinfo is None
        else moment.astimezone(UTC)
    )
    return utc_moment.strftime("%Y-%m-%d %H:%M UTC")


def format_abbreviated_authors(authors: list[str]) -> str:
    if not authors:
        return "Unknown Authors"
    if len(authors) == 1:
        return authors[0]
    if len(authors) == 2:
        return f"{authors[0]}, {authors[1]}"
    return f"{authors[0]} et al."


def format_full_authors(authors: list[str]) -> str:
    if not authors:
        return "Unknown Authors"
    return ", ".join(authors)


def _is_pdf_url(url: str) -> bool:
    lowered = url.lower().split("#", maxsplit=1)[0]
    path_part = lowered.split("?", maxsplit=1)[0]
    return (
        path_part.endswith(".pdf")
        or "/pdf/" in path_part
        or "blobtype=pdf" in lowered
        or "pdf=render" in lowered
    )


def safe_script_json(payload: Any) -> str:
    """Serialize JSON safely for inline `<script type="application/json">` blocks."""
    raw = json.dumps(payload, ensure_ascii=False)
    return (
        raw.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
    )


@dataclass(frozen=True)
class TopicPillView:
    label: str
    is_former_personal: bool


@dataclass(frozen=True)
class TopicFilterChipView:
    label: str
    count: int
    is_former_personal: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "count": self.count,
            "is_former_personal": self.is_former_personal,
        }


@dataclass(frozen=True)
class CardView:
    card_key: str
    paper_id: str
    digest_scope: OriginDigestKind
    title: str
    short_authors: str
    full_authors: str
    published_date_iso: str
    source: str
    synthesis_basis: str
    relevance_score: int
    topical_fit: int | None
    quality_and_novelty: int | None
    publication_type_label: str | None
    topic_pills: tuple[TopicPillView, ...]
    topics_heading: str
    topics_json: str
    topics_lower_json: str
    identity_keys_json: str
    brief_takeaway: str
    extended_summary: ExtendedSummary
    canonical_url: str
    distinct_open_access_url: str | None
    oa_label: str
    local_pdf_href: str | None
    initial_feedback: FeedbackSentiment | None


@dataclass(frozen=True)
class ArchiveLinkView:
    href: str
    label: str
    digest_date: str | None
    badge: str | None
    is_current: bool


@dataclass(frozen=True)
class GlobalDiagnosticBannerView:
    sanitized: bool
    heading: str
    timestamp: str
    summary: str
    remediation: str


@dataclass(frozen=True)
class SharedWarningsBannerView:
    sanitized: bool
    summary: str
    items: tuple[str, ...]


@dataclass(frozen=True)
class PersonalZeroStateView:
    kind: str
    heading: str
    message: str
    is_slim_strip: bool
    cta_href: str | None = None
    cta_label: str | None = None


def _format_publication_type_label(raw: str | None) -> str | None:
    if not raw or not raw.strip():
        return None
    mapping = {
        "research_article": "Research Article",
        "preprint": "Preprint",
        "review": "Review",
        "commentary": "Commentary",
        "editorial": "Editorial",
    }
    cleaned = raw.strip().lower()
    return mapping.get(cleaned, cleaned.replace("_", " ").title())


def _build_card_views(
    entries: Sequence[DigestPaper],
    *,
    scope: OriginDigestKind,
    active_profile_topics_lower: frozenset[str] | None,
    feedback_items: Sequence[Feedback],
    local_pdf_href_for: Callable[[str], str | None] | None,
) -> list[CardView]:
    cards: list[CardView] = []
    for idx, entry in enumerate(entries):
        paper = entry.paper
        pills: list[TopicPillView] = []
        for topic_name in entry.matched_topics:
            is_former = (
                scope == "personal"
                and active_profile_topics_lower is not None
                and topic_name.lower() not in active_profile_topics_lower
            )
            pills.append(TopicPillView(label=topic_name, is_former_personal=is_former))

        distinct_oa = paper.distinct_open_access_url
        oa_label = "Open Access PDF" if (distinct_oa and _is_pdf_url(distinct_oa)) else "Open Access"
        local_href = local_pdf_href_for(paper.paper_id) if local_pdf_href_for is not None else None
        identity_keys = sorted(PaperIdentity.from_paper(paper).keys)
        dedup_topics = list(dict.fromkeys(entry.matched_topics))
        cards.append(
            CardView(
                card_key=f"{scope}-{idx}-{paper.paper_id}",
                paper_id=paper.paper_id,
                digest_scope=scope,
                title=paper.title,
                short_authors=format_abbreviated_authors(paper.authors),
                full_authors=format_full_authors(paper.authors),
                published_date_iso=paper.published_date.isoformat(),
                source=paper.source,
                synthesis_basis=entry.synthesis_basis,
                relevance_score=entry.relevance_score,
                topical_fit=entry.topical_fit,
                quality_and_novelty=entry.quality_and_novelty,
                publication_type_label=_format_publication_type_label(paper.publication_type),
                topic_pills=tuple(pills),
                topics_heading=", ".join(entry.matched_topics),
                topics_json=json.dumps(dedup_topics, ensure_ascii=False),
                topics_lower_json=json.dumps([t.lower() for t in dedup_topics], ensure_ascii=False),
                identity_keys_json=json.dumps(identity_keys, ensure_ascii=False),
                brief_takeaway=entry.brief.takeaway,
                extended_summary=entry.extended_summary,
                canonical_url=paper.canonical_url,
                distinct_open_access_url=distinct_oa,
                oa_label=oa_label,
                local_pdf_href=local_href,
                initial_feedback=feedback_sentiment_for_paper(feedback_items, paper),
            )
        )
    return cards


def _build_merged_topic_chips(
    *,
    personal_entries: Sequence[DigestPaper],
    shared_entries: Sequence[DigestPaper],
    active_profile_topics_lower: frozenset[str] | None,
) -> list[TopicFilterChipView]:
    """Derive edition-driven Topic chips ordering Personal Topics first and merging case-insensitively."""
    display_by_lower: dict[str, str] = {}
    counts_by_lower: dict[str, int] = {}
    has_shared_match: set[str] = set()
    has_personal_match: set[str] = set()

    for entry in personal_entries:
        seen_on_card: set[str] = set()
        for label in entry.matched_topics:
            low = label.lower()
            if low in seen_on_card:
                continue
            seen_on_card.add(low)
            display_by_lower.setdefault(low, label)
            counts_by_lower[low] = counts_by_lower.get(low, 0) + 1
            has_personal_match.add(low)

    for entry in shared_entries:
        seen_on_card = set()
        for label in entry.matched_topics:
            low = label.lower()
            if low in seen_on_card:
                continue
            seen_on_card.add(low)
            display_by_lower.setdefault(low, label)
            counts_by_lower[low] = counts_by_lower.get(low, 0) + 1
            has_shared_match.add(low)

    chips: list[TopicFilterChipView] = []
    for low, display_label in display_by_lower.items():
        only_personal = low in has_personal_match and low not in has_shared_match
        is_former = (
            only_personal
            and active_profile_topics_lower is not None
            and low not in active_profile_topics_lower
        )
        chips.append(
            TopicFilterChipView(
                label=display_label,
                count=counts_by_lower[low],
                is_former_personal=is_former,
            )
        )
    return chips


def _classify_personal_zero_state(
    *,
    profile: Profile | None,
    personal_digest: PersonalDigest | None,
    digest_date: date | None,
    latest_date: date | None,
    topics_result: ProfileTopicsReadResult | None,
    is_home_route: bool,
    dry_run: bool,
) -> PersonalZeroStateView | None:
    if profile is None or digest_date is None:
        return None
    if personal_digest is not None and personal_digest.papers:
        return None

    date_iso = digest_date.isoformat()

    # Curated 0-Paper Personal Digest row exists (State c)
    if personal_digest is not None:
        msg = (
            f"No newly published Papers met your Personal Digest Triage threshold for {date_iso} "
            "(completed with partial degradation warnings)."
            if personal_digest.warnings
            else f"No newly published Papers met your Personal Digest Triage threshold for {date_iso}."
        )
        return PersonalZeroStateView(
            kind="quiet_day",
            heading="No Qualifying Personal Digest Papers Today",
            message=msg,
            is_slim_strip=False,
            cta_href="/profile/topics",
            cta_label="Manage Personal Topics",
        )

    # Dry-run --profile preview with 0 resulting Papers
    if dry_run:
        if topics_result is not None and topics_result.config is not None and not topics_result.config.topics:
            return PersonalZeroStateView(
                kind="zero_topics_onboarding",
                heading="Configure Personal Topics to Start Curation",
                message=(
                    "Configure 1–8 Personal Topics (or clone from Shared Topics) to start daily "
                    "Personal Digest curation — Feedback on Shared Digest Papers already warm-starts Triage."
                ),
                is_slim_strip=False,
                cta_href="/profile/topics",
                cta_label="Configure Personal Topics",
            )
        return PersonalZeroStateView(
            kind="quiet_day",
            heading="No Qualifying Personal Digest Papers in Preview",
            message=f"No newly published Papers met your Personal Digest Triage threshold for {date_iso}.",
            is_slim_strip=False,
            cta_href=None,
            cta_label=None,
        )

    is_latest = latest_date is not None and digest_date == latest_date
    has_curation_error = (
        (topics_result is not None and not topics_result.is_valid)
        or profile.last_curation_status in {"config_error", "error"}
    )
    if is_latest and has_curation_error and is_home_route:
        return PersonalZeroStateView(
            kind="curation_error_skipped",
            heading="Today's Personal Digest Was Skipped",
            message=(
                "Today's Personal Digest was skipped due to a Personal Topic configuration "
                "or curation error. Review your Personal Topics configuration to resume curation."
            ),
            is_slim_strip=False,
            cta_href="/profile/topics",
            cta_label="Repair Personal Topics",
        )

    if is_latest and not has_curation_error:
        topic_count = (
            len(topics_result.config.topics)
            if (topics_result is not None and topics_result.config is not None)
            else 0
        )
        if topic_count == 0:
            # State (a) — Zero-Topic onboarding
            return PersonalZeroStateView(
                kind="zero_topics_onboarding",
                heading="Configure Personal Topics to Start Curation",
                message=(
                    "Configure 1–8 Personal Topics (or clone from Shared Topics) to start daily "
                    "Personal Digest curation — you can already record Feedback on Shared Digest "
                    "Papers below to warm-start Triage."
                ),
                is_slim_strip=False,
                cta_href="/profile/topics",
                cta_label="Configure Personal Topics",
            )

        # State (b) — Pending scheduled curation (1..8 valid Topics, no active curation error)
        noun = "Personal Topic" if topic_count == 1 else "Personal Topics"
        return PersonalZeroStateView(
            kind="pending_curation",
            heading="Personal Digest Awaiting Next Scheduled Run",
            message=(
                f"{topic_count} {noun} configured — your Personal Digest will curate on the next "
                "scheduled run. Feedback recorded on Shared Digest Papers today will condition that run."
            ),
            is_slim_strip=False,
            cta_href="/profile/topics",
            cta_label="Edit Personal Topics",
        )

    # State (d) — Historical uncurated archive edition (digest_date < latest_date)
    created_utc_date = profile.created_at.astimezone(UTC).date()
    if digest_date < created_utc_date:
        return PersonalZeroStateView(
            kind="historical_pre_creation",
            heading="Pre-Profile Historical Edition",
            message=(
                f"Published before @{profile.handle} was created — showing the Shared Digest. "
                "Feedback on historical Shared Digest cards still conditions future Personal Digests."
            ),
            is_slim_strip=True,
            cta_href="/profile/topics",
            cta_label="Personal Topics",
        )
    return PersonalZeroStateView(
        kind="historical_uncurated",
        heading="No Personal Digest Curated for This Date",
        message=(
            f"No Personal Digest was curated for @{profile.handle} on {date_iso} — showing the Shared "
            "Digest. Feedback on Shared Digest cards still conditions future Personal Digests."
        ),
        is_slim_strip=True,
        cta_href="/profile/topics",
        cta_label="Personal Topics",
    )


def render_digest_page(
    *,
    digest: Digest | None,
    archive_dates: Sequence[date] = (),
    profile: Profile | None = None,
    csrf_token: str | None = None,
    personal_digest: PersonalDigest | None = None,
    topics_result: ProfileTopicsReadResult | None = None,
    feedback_items: Sequence[Feedback] = (),
    run_diagnostic: DiagnosticFailureBanner | None = None,
    is_home_route: bool = True,
    dry_run: bool = False,
    dry_run_banner: str | None = None,
    local_pdf_href_for: Callable[[str], str | None] | None = None,
) -> str:
    """Render the dual-layout desert flip-card Digest HTML for live web routes or dry-run previews."""
    ordered_dates = sorted(set(archive_dates), reverse=True)
    latest_date = ordered_dates[0] if ordered_dates else (digest.digest_date if digest else None)
    current_date = digest.digest_date if digest is not None else None
    current_date_iso = current_date.isoformat() if current_date is not None else None

    initial_layout: LayoutPreference = (
        profile.default_layout if profile is not None else "workbench"
    )

    active_profile_topics_lower: frozenset[str] | None = None
    if profile is not None and topics_result is not None and topics_result.config is not None:
        active_profile_topics_lower = frozenset(
            t.name.lower() for t in topics_result.config.topics
        )

    personal_entries = personal_digest.papers if personal_digest is not None else []
    shared_entries = digest.papers if digest is not None else []

    personal_cards = _build_card_views(
        personal_entries,
        scope="personal",
        active_profile_topics_lower=active_profile_topics_lower,
        feedback_items=feedback_items,
        local_pdf_href_for=local_pdf_href_for,
    )
    shared_cards = _build_card_views(
        shared_entries,
        scope="shared",
        active_profile_topics_lower=None,
        feedback_items=feedback_items,
        local_pdf_href_for=local_pdf_href_for,
    )

    chips_all = _build_merged_topic_chips(
        personal_entries=personal_entries,
        shared_entries=shared_entries,
        active_profile_topics_lower=active_profile_topics_lower,
    )
    chips_personal = _build_merged_topic_chips(
        personal_entries=personal_entries,
        shared_entries=(),
        active_profile_topics_lower=active_profile_topics_lower,
    )
    chips_shared = _build_merged_topic_chips(
        personal_entries=(),
        shared_entries=shared_entries,
        active_profile_topics_lower=None,
    )

    workbench_topics_initial = chips_all if profile is not None else chips_shared
    initial_workbench_total = (
        len(personal_cards) + len(shared_cards) if profile is not None else len(shared_cards)
    )
    field_grid_topics = chips_all if (personal_cards or shared_cards) else []

    filter_metadata = {
        "workbench": {
            "all": [c.to_dict() for c in chips_all],
            "personal": [c.to_dict() for c in chips_personal],
            "shared": [c.to_dict() for c in chips_shared],
        },
        "totals": {
            "all": len(personal_cards) + len(shared_cards),
            "personal": len(personal_cards),
            "shared": len(shared_cards),
        },
    }

    archive_links: list[ArchiveLinkView] = []
    if not dry_run and ordered_dates:
        archive_links.append(
            ArchiveLinkView(
                href="/",
                label="Latest",
                digest_date=None,
                badge=None,
                is_current=is_home_route,
            )
        )
        for d in ordered_dates:
            d_iso = d.isoformat()
            archive_links.append(
                ArchiveLinkView(
                    href=f"/digests/{d_iso}",
                    label=d_iso,
                    digest_date=d_iso,
                    badge="Latest" if d == latest_date else None,
                    is_current=(not is_home_route and current_date == d),
                )
            )

    # Audience-tiered global run_diagnostics (GET / only)
    global_diagnostic_banner: GlobalDiagnosticBannerView | None = None
    if is_home_route and run_diagnostic is not None:
        ts_str = format_utc_timestamp(run_diagnostic.failed_at)
        if profile is not None:
            global_diagnostic_banner = GlobalDiagnosticBannerView(
                sanitized=False,
                heading=run_diagnostic.heading,
                timestamp=ts_str,
                summary=run_diagnostic.summary,
                remediation=run_diagnostic.remediation,
            )
        else:
            sanitized_msg = (
                "Initial Digest curation pending."
                if digest is None
                else f"Scheduled Digest update did not complete at {ts_str}; showing the latest published Shared Digest."
            )
            global_diagnostic_banner = GlobalDiagnosticBannerView(
                sanitized=True,
                heading="Status Notice",
                timestamp=ts_str,
                summary=sanitized_msg,
                remediation="",
            )

    # Shared Digest partial-run warnings (sanitized for public visitors; full for signed-in or local dry-run)
    shared_warnings_banner: SharedWarningsBannerView | None = None
    if digest is not None and digest.warnings:
        if profile is not None or dry_run:
            shared_warnings_banner = SharedWarningsBannerView(
                sanitized=False,
                summary="Published from available Sources and Papers while transient errors occurred:",
                items=tuple(digest.warnings),
            )
        else:
            shared_warnings_banner = SharedWarningsBannerView(
                sanitized=True,
                summary="Published from available Sources while partial Source degradation occurred.",
                items=(),
            )

    # Private per-Profile curation error & partial warnings
    profile_error_banner: str | None = None
    if is_home_route and not dry_run and profile is not None:
        if topics_result is not None and not topics_result.is_valid:
            profile_error_banner = (
                f"Your Personal Topics file is malformed ({topics_result.error})."
            )
        elif profile.last_curation_error:
            profile_error_banner = profile.last_curation_error

    personal_warnings = (
        list(personal_digest.warnings)
        if (profile is not None and personal_digest is not None and personal_digest.warnings)
        else []
    )

    # Mid-day topics_fingerprint drift notice (GET / only)
    topics_drift_notice: str | None = None
    if (
        is_home_route
        and not dry_run
        and profile is not None
        and personal_digest is not None
        and topics_result is not None
        and topics_result.config is not None
        and topics_result.config.canonical_fingerprint() != personal_digest.topics_fingerprint
    ):
        if not topics_result.config.topics:
            topics_drift_notice = (
                "Personal Topics cleared — Personal Digest curation paused starting next run."
            )
        else:
            topics_drift_notice = (
                "Personal Topics updated since this edition was curated — changes apply on the next scheduled run."
            )

    personal_zero_state = _classify_personal_zero_state(
        profile=profile,
        personal_digest=personal_digest,
        digest_date=current_date,
        latest_date=latest_date,
        topics_result=topics_result,
        is_home_route=is_home_route,
        dry_run=dry_run,
    )

    empty_shared_message = ""
    if digest is not None and not shared_cards:
        gen_ts = format_utc_timestamp(digest.generated_at)
        empty_shared_message = (
            f"Scheduled curation run completed with partial degradation at {gen_ts} "
            f"for the {current_date_iso} Digest edition; healthy Sources returned no qualifying "
            "Papers passing Triage thresholds today."
            if digest.warnings
            else f"Scheduled curation run succeeded cleanly at {gen_ts} "
            f"for the {current_date_iso} Digest edition with no qualifying Papers passing Triage "
            "thresholds today."
        )

    title_prefix = "Dry-Run Preview — " if dry_run else ""
    title_suffix = f" — {current_date_iso}" if current_date_iso else ""
    page_title = f"{title_prefix}Daily Reading List Digest{title_suffix}"

    template = get_jinja_env().get_template("digest.html")
    return template.render(
        page_title=page_title,
        initial_layout=initial_layout,
        profile=profile,
        csrf_token=csrf_token or "",
        dry_run=dry_run,
        dry_run_banner=dry_run_banner,
        has_digest=digest is not None,
        current_date_iso=current_date_iso,
        personal_cards=personal_cards,
        shared_cards=shared_cards,
        workbench_topics_initial=workbench_topics_initial,
        initial_workbench_total=initial_workbench_total,
        field_grid_topics=field_grid_topics,
        filter_metadata_json=safe_script_json(filter_metadata),
        archive_links=archive_links,
        global_diagnostic_banner=global_diagnostic_banner,
        shared_warnings_banner=shared_warnings_banner,
        profile_error_banner=profile_error_banner,
        personal_warnings=personal_warnings,
        topics_drift_notice=topics_drift_notice,
        personal_zero_state=personal_zero_state,
        empty_shared_message=empty_shared_message,
    )


def render_not_found_page(*, heading: str, detail: str) -> str:
    template = get_jinja_env().get_template("not_found.html")
    return template.render(heading=heading, detail=detail)


def build_live_pdf_lookup(pdf_cache: PdfCache) -> Callable[[str], str | None]:
    def _lookup(paper_id: str) -> str | None:
        target = pdf_cache.path_for(paper_id)
        if not target.is_file():
            return None
        return f"/pdfs/{quote(target.name, safe='._-~')}"

    return _lookup


def _build_relative_pdf_lookup(
    pdf_cache: PdfCache | None,
    *,
    output_dir: Path,
) -> Callable[[str], str | None] | None:
    if pdf_cache is None:
        return None
    return lambda paper_id: pdf_cache.relative_href_from(paper_id, from_dir=output_dir)


def write_dry_run_preview_html(
    *,
    output_dir: Path,
    digest: Digest,
    pdf_cache: PdfCache | None = None,
) -> Path:
    """Write a self-contained `file://`-safe Shared Digest preview to `output/dry-run.html`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    preview_path = output_dir / "dry-run.html"
    banner = (
        "Candidate Papers were not marked seen in SQLite, cached PDFs were not written, "
        "and historical Digest records remain unchanged."
    )
    html_text = render_digest_page(
        digest=digest,
        dry_run=True,
        dry_run_banner=banner,
        local_pdf_href_for=_build_relative_pdf_lookup(pdf_cache, output_dir=output_dir),
    )
    preview_path.write_text(html_text, encoding="utf-8")
    return preview_path


def write_profile_dry_run_preview_html(
    *,
    output_dir: Path,
    profile: Profile,
    personal_digest: PersonalDigest | None,
    shared_digest: Digest,
    topics_result: ProfileTopicsReadResult,
    feedback_items: Sequence[Feedback],
    reused_persisted_shared: bool,
    pdf_cache: PdfCache | None = None,
) -> Path:
    """Write a self-contained `file://`-safe `3 + 12` Profile preview to `output/dry-run-<handle>.html`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    preview_path = output_dir / f"dry-run-{profile.handle}.html"
    shared_source_note = (
        "reused today's persisted Shared Digest from SQLite"
        if reused_persisted_shared
        else "curated an ephemeral in-memory Shared Digest"
    )
    disabled_note = (
        f" [Profile @{profile.handle} is currently disabled; previewing read-only.]"
        if profile.status == "disabled"
        else ""
    )
    banner = (
        f"Preview for @{profile.handle} ({shared_source_note}). Zero SQLite, seen-cache, "
        f"or PDF writes occurred; Feedback and layout-default controls are inert.{disabled_note}"
    )
    html_text = render_digest_page(
        digest=shared_digest,
        profile=profile,
        personal_digest=personal_digest,
        topics_result=topics_result,
        feedback_items=feedback_items,
        dry_run=True,
        dry_run_banner=banner,
        local_pdf_href_for=_build_relative_pdf_lookup(pdf_cache, output_dir=output_dir),
    )
    preview_path.write_text(html_text, encoding="utf-8")
    return preview_path


__all__ = [
    "DiagnosticFailureBanner",
    "build_live_pdf_lookup",
    "format_abbreviated_authors",
    "format_full_authors",
    "format_utc_timestamp",
    "get_jinja_env",
    "render_digest_page",
    "render_not_found_page",
    "safe_script_json",
    "write_dry_run_preview_html",
    "write_profile_dry_run_preview_html",
]
