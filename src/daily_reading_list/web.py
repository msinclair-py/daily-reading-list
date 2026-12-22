"""FastAPI ASGI web service for Daily Reading List."""

from __future__ import annotations

import json
import re
import secrets
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final
from urllib.parse import parse_qs, urlsplit

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response
from pydantic import ValidationError

from daily_reading_list.config import (
    load_models_config,
    load_topics_config,
    resolve_models_config_path,
)
from daily_reading_list.digest_store import SqliteDigestStore
from daily_reading_list.domain import (
    MAX_PERSONAL_DIGEST_PAPERS,
    MIN_PERSONAL_DIGEST_PAPERS,
    Feedback,
    FeedbackSentiment,
    LayoutPreference,
    PersonalDigest,
    Profile,
    ProfileSession,
)
from daily_reading_list.pdf_cache import PdfCache
from daily_reading_list.personal_digest_store import SqlitePersonalDigestStore
from daily_reading_list.profile_store import SESSION_SLIDING_TTL, SqliteProfileStore
from daily_reading_list.profiles import (
    ProfileTopic,
    ProfileTopicsConfig,
    ProfileTopicsReadResult,
    format_validation_errors,
    generate_session_credentials,
    hash_password,
    hash_session_token,
    load_profile_topics_result,
    save_profile_topics_config,
    verify_password,
)
from daily_reading_list.renderer import (
    build_live_pdf_lookup,
    format_utc_timestamp,
    get_jinja_env,
    render_digest_page,
    render_not_found_page,
    safe_script_json,
)

if TYPE_CHECKING:
    from daily_reading_list.harness import HarnessRunner

SESSION_COOKIE_NAME: Final = "drl_session"
SESSION_MAX_AGE_SECONDS: Final = int(SESSION_SLIDING_TTL.total_seconds())
_ISO_DATE_RE: Final = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_LOCAL_LOOPBACK_HOSTS: Final = frozenset({"127.0.0.1", "localhost", "::1", "testserver"})

_LOGIN_THROTTLE_MAX_FAILURES: Final = 5
_LOGIN_THROTTLE_WINDOW: Final = timedelta(minutes=5)
_MIN_PASSWORD_LENGTH: Final = 8
_MAX_PASSWORD_LENGTH: Final = 256
_DUMMY_PASSWORD_HASH: Final = hash_password("dummy-constant-time-mitigation-secret")


class _LoginThrottleTracker:
    """In-memory sliding-window failed-login rate limiter driven by HarnessRunner.clock()."""

    def __init__(self) -> None:
        self._failures_by_key: dict[str, list[datetime]] = {}

    def _prune(self, key: str, now: datetime) -> list[datetime]:
        cutoff = now - _LOGIN_THROTTLE_WINDOW
        recent = [ts for ts in self._failures_by_key.get(key, ()) if ts > cutoff]
        if recent:
            self._failures_by_key[key] = recent
        else:
            self._failures_by_key.pop(key, None)
        return recent

    def retry_after_seconds(self, *, client_ip: str, handle: str, now: datetime) -> int | None:
        for key in (f"ip:{client_ip}", f"profile:{client_ip}:{handle}"):
            recent = self._prune(key, now)
            if len(recent) >= _LOGIN_THROTTLE_MAX_FAILURES:
                oldest = recent[0]
                remaining = int((oldest + _LOGIN_THROTTLE_WINDOW - now).total_seconds())
                return max(1, remaining)
        return None

    def record_failure(self, *, client_ip: str, handle: str, now: datetime) -> None:
        for key in (f"ip:{client_ip}", f"profile:{client_ip}:{handle}"):
            recent = self._prune(key, now)
            recent.append(now)
            self._failures_by_key[key] = recent

    def clear_success(self, *, client_ip: str, handle: str) -> None:
        self._failures_by_key.pop(f"profile:{client_ip}:{handle}", None)


def _sanitize_next_path(raw_next: str | None) -> str:
    if not raw_next:
        return "/"
    candidate = raw_next.strip()
    if not candidate.startswith("/") or candidate.startswith(("//", "/\\")):
        return "/"
    parsed = urlsplit(candidate)
    if parsed.scheme or parsed.netloc:
        return "/"
    return candidate


def _effective_scheme(request: Request) -> str:
    forwarded_proto = request.headers.get("x-forwarded-proto", "")
    if forwarded_proto:
        first_proto = forwarded_proto.split(",", maxsplit=1)[0].strip().lower()
        if first_proto in {"https", "http"}:
            return first_proto
    return request.url.scheme.lower()


def _effective_host(request: Request) -> str:
    forwarded_host = request.headers.get("x-forwarded-host", "")
    if forwarded_host:
        return forwarded_host.split(",", maxsplit=1)[0].strip().lower()
    host_hdr = request.headers.get("host", "")
    if host_hdr:
        return host_hdr.strip().lower()
    return request.url.netloc.lower()


def _should_use_secure_cookie(request: Request) -> bool:
    if _effective_scheme(request) == "https":
        return True
    hostname = (request.url.hostname or "").lower()
    return hostname not in _LOCAL_LOOPBACK_HOSTS


def _client_ip(request: Request) -> str:
    forwarded_for = request.headers.get("x-forwarded-for", "")
    if forwarded_for:
        first_ip = forwarded_for.split(",", maxsplit=1)[0].strip()
        if first_ip:
            return first_ip
    if request.client is not None and request.client.host:
        return request.client.host
    return "local"


def _validate_same_origin(request: Request) -> bool:
    sec_fetch_site = request.headers.get("sec-fetch-site", "").strip().lower()
    if sec_fetch_site and sec_fetch_site not in {"same-origin", "none"}:
        return False

    expected_scheme = _effective_scheme(request)
    expected_host = _effective_host(request)

    origin_hdr = request.headers.get("origin", "").strip()
    if origin_hdr:
        if origin_hdr.lower() == "null":
            return False
        parsed_origin = urlsplit(origin_hdr)
        return (
            parsed_origin.scheme.lower() == expected_scheme
            and parsed_origin.netloc.lower() == expected_host
        )

    referer_hdr = request.headers.get("referer", "").strip()
    if referer_hdr:
        parsed_ref = urlsplit(referer_hdr)
        if (
            parsed_ref.scheme.lower() != expected_scheme
            or parsed_ref.netloc.lower() != expected_host
        ):
            return False
    return True


async def _parse_urlencoded_form(request: Request) -> dict[str, list[str]]:
    body_bytes = await request.body()
    if not body_bytes:
        return {}
    return parse_qs(body_bytes.decode("utf-8", errors="replace"), keep_blank_values=True)


def _first_form_value(form_data: dict[str, list[str]], key: str, default: str = "") -> str:
    values = form_data.get(key)
    return values[0] if values else default


def _parse_strict_iso_date(raw: str) -> date | None:
    if not _ISO_DATE_RE.fullmatch(raw):
        return None
    try:
        return date.fromisoformat(raw)
    except ValueError:
        return None


def _desert_404_response(heading: str, detail: str) -> HTMLResponse:
    return HTMLResponse(
        content=render_not_found_page(heading=heading, detail=detail),
        status_code=404,
    )


@dataclass(frozen=True)
class _TopicCardDraft:
    name: str
    intent: str
    keywords: str
    exclude_keywords: str
    max_papers: str


def _split_form_keywords(raw: str) -> list[str]:
    return [part.strip() for part in re.split(r"[,\n]+", raw) if part.strip()]


@dataclass(frozen=True)
class _SelectableModelsContext:
    options: list[dict[str, str]]
    selectable_names: frozenset[str]
    default_triage_label: str
    default_summarizer_label: str


@dataclass(frozen=True)
class _AdminModelsContext:
    options: list[dict[str, Any]]
    all_names: frozenset[str]
    default_triage_label: str
    default_summarizer_label: str


def _load_admin_models_context(workspace_dir: Path) -> _AdminModelsContext:
    models_file = resolve_models_config_path(workspace_dir)
    if not models_file.is_file():
        return _AdminModelsContext(
            options=[],
            all_names=frozenset(),
            default_triage_label="models.json Default",
            default_summarizer_label="models.json Default",
        )
    try:
        cfg = load_models_config(models_file)
    except (OSError, ValidationError, ValueError):
        return _AdminModelsContext(
            options=[],
            all_names=frozenset(),
            default_triage_label="models.json Default",
            default_summarizer_label="models.json Default",
        )
    triage_name, summarizer_name = cfg.stage_profile_names()
    triage_label = cfg.profiles[triage_name].display_label(triage_name)
    summarizer_label = cfg.profiles[summarizer_name].display_label(summarizer_name)
    return _AdminModelsContext(
        options=[
            {
                "name": name,
                "label": prof.display_label(name),
                "user_selectable": prof.user_selectable,
            }
            for name, prof in cfg.profiles.items()
        ],
        all_names=frozenset(cfg.profiles.keys()),
        default_triage_label=f"models.json Default — {triage_label}",
        default_summarizer_label=f"models.json Default — {summarizer_label}",
    )


@dataclass(frozen=True)
class _CurationPrefsDraft:
    max_papers: str
    triage_model_profile: str
    summarizer_model_profile: str


def _load_selectable_models_context(workspace_dir: Path) -> _SelectableModelsContext:
    models_file = resolve_models_config_path(workspace_dir)
    if not models_file.is_file():
        return _SelectableModelsContext(
            options=[],
            selectable_names=frozenset(),
            default_triage_label="Site Default",
            default_summarizer_label="Site Default",
        )
    try:
        cfg = load_models_config(models_file)
    except (OSError, ValidationError, ValueError):
        return _SelectableModelsContext(
            options=[],
            selectable_names=frozenset(),
            default_triage_label="Site Default",
            default_summarizer_label="Site Default",
        )
    triage_name, summarizer_name = cfg.stage_profile_names()
    triage_label = cfg.profiles[triage_name].display_label(triage_name)
    summarizer_label = cfg.profiles[summarizer_name].display_label(summarizer_name)
    selectable = cfg.user_selectable_profiles()
    return _SelectableModelsContext(
        options=[{"name": name, "label": prof.display_label(name)} for name, prof in selectable],
        selectable_names=frozenset(name for name, _ in selectable),
        default_triage_label=f"Site Default — {triage_label}",
        default_summarizer_label=f"Site Default — {summarizer_label}",
    )


def _prefs_draft_from_profile(profile: Profile) -> _CurationPrefsDraft:
    return _CurationPrefsDraft(
        max_papers=str(profile.max_papers),
        triage_model_profile=profile.triage_model_profile or "",
        summarizer_model_profile=profile.summarizer_model_profile or "",
    )


def _validate_curation_preferences_form(
    form_data: dict[str, list[str]],
    *,
    profile: Profile,
    models_ctx: _SelectableModelsContext,
) -> tuple[int, str | None, str | None, _CurationPrefsDraft, list[str]]:
    errors: list[str] = []
    if "profile_max_papers" in form_data:
        raw_max = _first_form_value(form_data, "profile_max_papers").strip()
    else:
        raw_max = str(profile.max_papers)

    parsed_max = profile.max_papers
    if not raw_max or not raw_max.lstrip("+-").isdigit():
        errors.append(
            f"Daily Personal Digest Paper limit must be an integer between "
            f"{MIN_PERSONAL_DIGEST_PAPERS} and {MAX_PERSONAL_DIGEST_PAPERS}."
        )
    else:
        candidate_max = int(raw_max)
        if not (MIN_PERSONAL_DIGEST_PAPERS <= candidate_max <= MAX_PERSONAL_DIGEST_PAPERS):
            errors.append(
                f"Daily Personal Digest Paper limit must be between "
                f"{MIN_PERSONAL_DIGEST_PAPERS} and {MAX_PERSONAL_DIGEST_PAPERS} (received {candidate_max})."
            )
        else:
            parsed_max = candidate_max

    if "triage_model_profile" in form_data:
        raw_triage = _first_form_value(form_data, "triage_model_profile").strip()
        chosen_triage: str | None = raw_triage or None
        if chosen_triage is not None and chosen_triage not in models_ctx.selectable_names:
            errors.append(f"Triage model '{chosen_triage}' is not in the selectable allowlist.")
    else:
        raw_triage = profile.triage_model_profile or ""
        chosen_triage = profile.triage_model_profile

    if "summarizer_model_profile" in form_data:
        raw_sum = _first_form_value(form_data, "summarizer_model_profile").strip()
        chosen_sum: str | None = raw_sum or None
        if chosen_sum is not None and chosen_sum not in models_ctx.selectable_names:
            errors.append(f"Summarizer model '{chosen_sum}' is not in the selectable allowlist.")
    else:
        raw_sum = profile.summarizer_model_profile or ""
        chosen_sum = profile.summarizer_model_profile

    draft = _CurationPrefsDraft(
        max_papers=raw_max,
        triage_model_profile=raw_triage,
        summarizer_model_profile=raw_sum,
    )
    return parsed_max, chosen_triage, chosen_sum, draft, errors


def _load_clonable_shared_topics(workspace_dir: Path) -> list[dict[str, Any]]:
    topics_file = workspace_dir / "topics.json"
    if not topics_file.is_file():
        return []
    try:
        global_cfg = load_topics_config(topics_file)
    except (OSError, ValidationError, ValueError):
        return []
    return [
        ProfileTopic.from_shared_topic(topic).model_dump(mode="json", exclude_none=True)
        for topic in global_cfg.topics
    ]


def _drafts_from_config(cfg: ProfileTopicsConfig) -> list[_TopicCardDraft]:
    return [
        _TopicCardDraft(
            name=t.name,
            intent=t.intent,
            keywords=", ".join(t.keywords),
            exclude_keywords=", ".join(t.exclude_keywords),
            max_papers=str(t.max_papers) if t.max_papers is not None else "",
        )
        for t in cfg.topics
    ]


def _render_profile_topics_html(
    *,
    runner: HarnessRunner,
    profile: Profile,
    csrf_token: str,
    editor_mode: str,
    card_drafts: list[_TopicCardDraft],
    raw_json_text: str,
    prefs_draft: _CurationPrefsDraft | None = None,
    recovery_error: str | None = None,
    validation_errors: list[str] | None = None,
    password_errors: list[str] | None = None,
    saved_notice: bool = False,
    password_changed_notice: bool = False,
    status_code: int = 200,
    headers: dict[str, str] | None = None,
) -> HTMLResponse:
    personal_store = _open_readonly_personal_store(runner)
    feedback_items = personal_store.list_feedback(profile.profile_id)
    shared_topics = _load_clonable_shared_topics(runner.workspace_dir)
    models_ctx = _load_selectable_models_context(runner.workspace_dir)
    effective_prefs = prefs_draft or _prefs_draft_from_profile(profile)
    template = get_jinja_env().get_template("profile_topics.html")
    content = template.render(
        profile=profile,
        csrf_token=csrf_token,
        editor_mode=editor_mode,
        card_drafts=card_drafts,
        raw_json_text=raw_json_text,
        prefs_draft=effective_prefs,
        min_personal_papers=MIN_PERSONAL_DIGEST_PAPERS,
        max_personal_papers=MAX_PERSONAL_DIGEST_PAPERS,
        selectable_models=models_ctx.options,
        default_triage_label=models_ctx.default_triage_label,
        default_summarizer_label=models_ctx.default_summarizer_label,
        recovery_error=recovery_error,
        validation_errors=validation_errors or [],
        password_errors=password_errors or [],
        saved_notice=saved_notice,
        password_changed_notice=password_changed_notice,
        shared_topics=shared_topics,
        shared_topics_json=safe_script_json(shared_topics),
        feedback_items=feedback_items,
    )
    return HTMLResponse(content=content, status_code=status_code, headers=headers)


def _render_admin_html(
    *,
    runner: HarnessRunner,
    profile: Profile,
    csrf_token: str,
    selected_triage: str,
    selected_summarizer: str,
    saved_notice: bool = False,
    validation_errors: list[str] | None = None,
    status_code: int = 200,
) -> HTMLResponse:
    models_ctx = _load_admin_models_context(runner.workspace_dir)
    settings = _open_readonly_digest_store(runner).get_shared_digest_model_settings()

    stale_warnings: list[str] = []
    if settings.triage_model_profile and settings.triage_model_profile not in models_ctx.all_names:
        stale_warnings.append(
            f"Saved Shared Digest Triage model '{settings.triage_model_profile}' is not present "
            "in models.json and will fall back to the models.json default until updated."
        )
    if (
        settings.summarizer_model_profile
        and settings.summarizer_model_profile not in models_ctx.all_names
    ):
        stale_warnings.append(
            f"Saved Shared Digest Summarizer model '{settings.summarizer_model_profile}' is not "
            "present in models.json and will fall back to the models.json default until updated."
        )

    updated_summary: str | None = None
    if settings.updated_at is not None:
        ts = format_utc_timestamp(settings.updated_at)
        if settings.updated_by_handle:
            updated_summary = f"Last updated {ts} by @{settings.updated_by_handle}."
        else:
            updated_summary = f"Last updated {ts}."

    template = get_jinja_env().get_template("admin.html")
    content = template.render(
        profile=profile,
        csrf_token=csrf_token,
        all_models=models_ctx.options,
        default_triage_label=models_ctx.default_triage_label,
        default_summarizer_label=models_ctx.default_summarizer_label,
        selected_triage=selected_triage,
        selected_summarizer=selected_summarizer,
        saved_notice=saved_notice,
        stale_warnings=stale_warnings,
        validation_errors=validation_errors or [],
        updated_summary=updated_summary,
    )
    return HTMLResponse(content=content, status_code=status_code)


def _render_login_html(
    *,
    next_url: str,
    prefill_handle: str = "",
    error_message: str | None = None,
    status_code: int = 200,
    headers: dict[str, str] | None = None,
) -> HTMLResponse:
    template = get_jinja_env().get_template("login.html")
    content = template.render(
        next_url=next_url,
        prefill_handle=prefill_handle,
        error_message=error_message,
    )
    return HTMLResponse(content=content, status_code=status_code, headers=headers)


def _db_path(runner: HarnessRunner) -> Path:
    return runner.workspace_dir / "data" / "digests.sqlite3"


def _open_readonly_digest_store(runner: HarnessRunner) -> SqliteDigestStore:
    return SqliteDigestStore(_db_path(runner), read_only=True)


def _open_writable_digest_store(runner: HarnessRunner) -> SqliteDigestStore:
    return SqliteDigestStore(_db_path(runner), read_only=False)


def _open_readonly_profile_store(runner: HarnessRunner) -> SqliteProfileStore:
    return SqliteProfileStore(_db_path(runner), read_only=True)


def _open_readonly_personal_store(runner: HarnessRunner) -> SqlitePersonalDigestStore:
    return SqlitePersonalDigestStore(_db_path(runner), read_only=True)


def _open_writable_profile_store(runner: HarnessRunner) -> SqliteProfileStore:
    return SqliteProfileStore(_db_path(runner), read_only=False)


def _open_writable_personal_store(runner: HarnessRunner) -> SqlitePersonalDigestStore:
    return SqlitePersonalDigestStore(_db_path(runner), read_only=False)


def _resolve_authenticated_session(
    request: Request,
    runner: HarnessRunner,
) -> tuple[Profile, ProfileSession] | None:
    raw_cookie = request.cookies.get(SESSION_COOKIE_NAME, "").strip()
    if not raw_cookie:
        return None
    if not _db_path(runner).is_file():
        return None
    auth_pair = _open_writable_profile_store(runner).authenticate_session(
        session_token_hash=hash_session_token(raw_cookie),
        now=runner.clock(),
    )
    if auth_pair is not None:
        request.state.sliding_session_token = raw_cookie
    return auth_pair


def _verify_csrf_and_origin(
    request: Request,
    session: ProfileSession,
    *,
    form_csrf_token: str | None = None,
) -> bool:
    if not _validate_same_origin(request):
        return False
    submitted = (request.headers.get("x-csrf-token") or form_csrf_token or "").strip()
    if not submitted:
        return False
    return secrets.compare_digest(submitted, session.csrf_token)


def _render_edition_response(
    *,
    request: Request,
    runner: HarnessRunner,
    target_date: date | None,
    is_home_route: bool,
) -> HTMLResponse:
    auth_pair = _resolve_authenticated_session(request, runner)
    profile = auth_pair[0] if auth_pair is not None else None
    csrf_token = auth_pair[1].csrf_token if auth_pair is not None else None

    digest_store = _open_readonly_digest_store(runner)
    archive_dates = digest_store.list_digest_dates()

    if is_home_route:
        digest = digest_store.find_digest(archive_dates[0]) if archive_dates else None
    else:
        assert target_date is not None
        digest = digest_store.find_digest(target_date)
        if digest is None:
            return _desert_404_response(
                heading=f"No Digest Published for {target_date.isoformat()}",
                detail=(
                    f"No Shared Digest edition exists for {target_date.isoformat()}. "
                    "Return to the latest edition or choose a published archive date."
                ),
            )

    personal_digest: PersonalDigest | None = None
    topics_result: ProfileTopicsReadResult | None = None
    feedback_items: list[Feedback] = []
    if profile is not None:
        personal_store = _open_readonly_personal_store(runner)
        topics_result = load_profile_topics_result(runner.workspace_dir, profile.handle)
        feedback_items = personal_store.list_feedback(profile.profile_id)
        if digest is not None:
            personal_digest = personal_store.find_personal_digest(
                profile.profile_id,
                digest.digest_date,
            )

    run_diagnostic = digest_store.get_run_diagnostic() if is_home_route else None
    pdf_cache = PdfCache(runner.workspace_dir / "output" / "pdfs")
    html_body = render_digest_page(
        digest=digest,
        archive_dates=archive_dates,
        profile=profile,
        csrf_token=csrf_token,
        personal_digest=personal_digest,
        topics_result=topics_result,
        feedback_items=feedback_items,
        run_diagnostic=run_diagnostic,
        is_home_route=is_home_route,
        dry_run=False,
        local_pdf_href_for=build_live_pdf_lookup(pdf_cache),
    )
    return HTMLResponse(content=html_body, status_code=200)


def build_web_app(runner: HarnessRunner) -> FastAPI:
    """Create the production FastAPI ASGI application bound to a HarnessRunner workspace."""
    app = FastAPI(
        title="Daily Reading List",
        openapi_url=None,
        docs_url=None,
        redoc_url=None,
    )
    app.state.runner = runner
    login_throttler = _LoginThrottleTracker()

    @app.middleware("http")
    async def refresh_sliding_session_cookie(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        response = await call_next(request)
        sliding_token = getattr(request.state, "sliding_session_token", None)
        if isinstance(sliding_token, str) and sliding_token:
            existing_cookies = response.headers.getlist("set-cookie")
            if not any(hdr.startswith(f"{SESSION_COOKIE_NAME}=") for hdr in existing_cookies):
                response.set_cookie(
                    key=SESSION_COOKIE_NAME,
                    value=sliding_token,
                    max_age=SESSION_MAX_AGE_SECONDS,
                    httponly=True,
                    samesite="lax",
                    secure=_should_use_secure_cookie(request),
                    path="/",
                )
        return response

    @app.get("/", response_class=HTMLResponse)
    def get_latest_digest(request: Request) -> HTMLResponse:
        return _render_edition_response(
            request=request,
            runner=runner,
            target_date=None,
            is_home_route=True,
        )

    @app.get("/index.html")
    def redirect_legacy_index() -> RedirectResponse:
        return RedirectResponse(url="/", status_code=301)

    @app.get("/login")
    def get_login_page(request: Request, next: str | None = None) -> Response:
        safe_next = _sanitize_next_path(next)
        if _resolve_authenticated_session(request, runner) is not None:
            return RedirectResponse(url=safe_next, status_code=303)
        return _render_login_html(next_url=safe_next)

    @app.post("/login")
    async def post_login(request: Request) -> Response:
        if not _validate_same_origin(request):
            return _render_login_html(
                next_url="/",
                error_message="Cross-origin sign-in request was rejected.",
                status_code=403,
            )

        form_data = await _parse_urlencoded_form(request)
        raw_handle = _first_form_value(form_data, "handle").strip().lower()
        password = _first_form_value(form_data, "password")
        safe_next = _sanitize_next_path(_first_form_value(form_data, "next", "/"))

        now = runner.clock()
        ip_addr = _client_ip(request)
        retry_after = login_throttler.retry_after_seconds(
            client_ip=ip_addr,
            handle=raw_handle,
            now=now,
        )
        if retry_after is not None:
            return _render_login_html(
                next_url=safe_next,
                prefill_handle=raw_handle,
                error_message=(
                    f"Too many failed sign-in attempts. Please wait {retry_after} seconds and try again."
                ),
                status_code=429,
                headers={"Retry-After": str(retry_after)},
            )

        profile_store = _open_readonly_profile_store(runner)
        profile = profile_store.find_profile_by_handle(raw_handle) if raw_handle else None
        if profile is None or profile.status != "active":
            verify_password(password, _DUMMY_PASSWORD_HASH)
            login_throttler.record_failure(client_ip=ip_addr, handle=raw_handle, now=now)
            return _render_login_html(
                next_url=safe_next,
                prefill_handle=raw_handle,
                error_message="Invalid Profile handle or password.",
                status_code=401,
            )

        if not verify_password(password, profile.password_hash):
            login_throttler.record_failure(client_ip=ip_addr, handle=raw_handle, now=now)
            return _render_login_html(
                next_url=safe_next,
                prefill_handle=raw_handle,
                error_message="Invalid Profile handle or password.",
                status_code=401,
            )

        login_throttler.clear_success(client_ip=ip_addr, handle=raw_handle)
        raw_token, token_hash, csrf_token = generate_session_credentials()
        _open_writable_profile_store(runner).create_session(
            profile_id=profile.profile_id,
            session_token_hash=token_hash,
            csrf_token=csrf_token,
            now=now,
        )

        redirect = RedirectResponse(url=safe_next, status_code=303)
        redirect.set_cookie(
            key=SESSION_COOKIE_NAME,
            value=raw_token,
            max_age=SESSION_MAX_AGE_SECONDS,
            httponly=True,
            samesite="lax",
            secure=_should_use_secure_cookie(request),
            path="/",
        )
        return redirect

    @app.post("/logout")
    async def post_logout(request: Request) -> Response:
        auth_pair = _resolve_authenticated_session(request, runner)
        if auth_pair is None:
            return Response(content="Authentication required.", status_code=403)
        _, session = auth_pair
        form_data = await _parse_urlencoded_form(request)
        form_csrf = _first_form_value(form_data, "csrf_token")
        if not _verify_csrf_and_origin(request, session, form_csrf_token=form_csrf):
            return Response(content="CSRF or origin validation failed.", status_code=403)

        _open_writable_profile_store(runner).delete_session(
            session_token_hash=session.session_token_hash
        )
        request.state.sliding_session_token = None
        redirect = RedirectResponse(url="/", status_code=303)
        redirect.delete_cookie(key=SESSION_COOKIE_NAME, path="/")
        return redirect

    @app.post("/profile/preferences")
    async def post_profile_preferences(request: Request) -> JSONResponse:
        auth_pair = _resolve_authenticated_session(request, runner)
        if auth_pair is None:
            return JSONResponse({"detail": "Authentication required."}, status_code=401)
        profile, session = auth_pair
        if not _verify_csrf_and_origin(request, session):
            return JSONResponse({"detail": "CSRF or origin validation failed."}, status_code=403)

        try:
            payload: Any = await request.json()
        except (json.JSONDecodeError, ValueError):
            return JSONResponse({"detail": "Invalid JSON request body."}, status_code=422)

        if not isinstance(payload, dict):
            return JSONResponse({"detail": "Expected JSON object."}, status_code=422)
        raw_layout = payload.get("default_layout")
        if raw_layout not in {"workbench", "field_grid"}:
            return JSONResponse(
                {"detail": "default_layout must be 'workbench' or 'field_grid'."},
                status_code=422,
            )
        chosen_layout: LayoutPreference = "field_grid" if raw_layout == "field_grid" else "workbench"
        updated = _open_writable_profile_store(runner).update_profile_default_layout(
            profile_id=profile.profile_id,
            default_layout=chosen_layout,
        )
        return JSONResponse({"default_layout": updated.default_layout}, status_code=200)

    @app.get("/admin")
    def get_admin(
        request: Request,
        saved: str | None = None,
    ) -> Response:
        auth_pair = _resolve_authenticated_session(request, runner)
        if auth_pair is None:
            return RedirectResponse(url="/login?next=/admin", status_code=303)
        profile, session = auth_pair
        if not profile.is_admin:
            return HTMLResponse(
                content="<h1>403 Forbidden</h1><p>Administrator access is required.</p>",
                status_code=403,
            )
        settings = _open_readonly_digest_store(runner).get_shared_digest_model_settings()
        return _render_admin_html(
            runner=runner,
            profile=profile,
            csrf_token=session.csrf_token,
            selected_triage=settings.triage_model_profile or "",
            selected_summarizer=settings.summarizer_model_profile or "",
            saved_notice=(saved == "1"),
        )

    @app.post("/admin/shared-models")
    async def post_admin_shared_models(request: Request) -> Response:
        auth_pair = _resolve_authenticated_session(request, runner)
        if auth_pair is None:
            return RedirectResponse(url="/login?next=/admin", status_code=303)
        profile, session = auth_pair
        if not profile.is_admin:
            return Response(content="Administrator access required.", status_code=403)

        form_data = await _parse_urlencoded_form(request)
        form_csrf = _first_form_value(form_data, "csrf_token")
        if not _verify_csrf_and_origin(request, session, form_csrf_token=form_csrf):
            return Response(content="CSRF or origin validation failed.", status_code=403)

        action = _first_form_value(form_data, "action").strip()
        if action == "reset_defaults":
            _open_writable_digest_store(runner).update_shared_digest_model_settings(
                triage_model_profile=None,
                summarizer_model_profile=None,
                updated_at=runner.clock(),
                updated_by_handle=profile.handle,
            )
            return RedirectResponse(url="/admin?saved=1", status_code=303)

        models_ctx = _load_admin_models_context(runner.workspace_dir)
        raw_triage = _first_form_value(form_data, "shared_triage_model_profile").strip()
        raw_sum = _first_form_value(form_data, "shared_summarizer_model_profile").strip()
        chosen_triage: str | None = raw_triage or None
        chosen_sum: str | None = raw_sum or None

        errors: list[str] = []
        if chosen_triage is not None and chosen_triage not in models_ctx.all_names:
            errors.append(
                f"Shared Digest Triage model '{chosen_triage}' was not found in models.json."
            )
        if chosen_sum is not None and chosen_sum not in models_ctx.all_names:
            errors.append(
                f"Shared Digest Summarizer model '{chosen_sum}' was not found in models.json."
            )
        if errors:
            return _render_admin_html(
                runner=runner,
                profile=profile,
                csrf_token=session.csrf_token,
                selected_triage=raw_triage,
                selected_summarizer=raw_sum,
                validation_errors=errors,
                status_code=422,
            )

        _open_writable_digest_store(runner).update_shared_digest_model_settings(
            triage_model_profile=chosen_triage,
            summarizer_model_profile=chosen_sum,
            updated_at=runner.clock(),
            updated_by_handle=profile.handle,
        )
        return RedirectResponse(url="/admin?saved=1", status_code=303)

    @app.get("/profile/topics")
    def get_profile_topics(
        request: Request,
        saved: str | None = None,
        password_changed: str | None = None,
    ) -> Response:
        auth_pair = _resolve_authenticated_session(request, runner)
        if auth_pair is None:
            return RedirectResponse(url="/login?next=/profile/topics", status_code=303)
        profile, session = auth_pair
        topics_res = load_profile_topics_result(runner.workspace_dir, profile.handle)
        if topics_res.config is None:
            return _render_profile_topics_html(
                runner=runner,
                profile=profile,
                csrf_token=session.csrf_token,
                editor_mode="raw",
                card_drafts=[],
                raw_json_text=topics_res.raw_text,
                recovery_error=topics_res.error,
                saved_notice=False,
                password_changed_notice=(password_changed == "1"),
            )
        return _render_profile_topics_html(
            runner=runner,
            profile=profile,
            csrf_token=session.csrf_token,
            editor_mode="cards",
            card_drafts=_drafts_from_config(topics_res.config),
            raw_json_text=topics_res.config.to_pretty_json(),
            saved_notice=(saved == "1"),
            password_changed_notice=(password_changed == "1"),
        )

    @app.get("/profile/topics.json")
    def get_profile_topics_json(request: Request) -> Response:
        auth_pair = _resolve_authenticated_session(request, runner)
        if auth_pair is None:
            return JSONResponse({"detail": "Authentication required."}, status_code=401)
        profile, _ = auth_pair
        topics_res = load_profile_topics_result(runner.workspace_dir, profile.handle)
        if topics_res.config is None:
            return JSONResponse(
                {"detail": f"On-disk topics.json is malformed: {topics_res.error}"},
                status_code=422,
            )
        return Response(
            content=topics_res.config.to_pretty_json(),
            media_type="application/json",
            headers={
                "Content-Disposition": f'attachment; filename="{profile.handle}-topics.json"'
            },
        )

    @app.post("/profile/topics")
    async def post_profile_topics(request: Request) -> Response:
        auth_pair = _resolve_authenticated_session(request, runner)
        if auth_pair is None:
            return RedirectResponse(url="/login?next=/profile/topics", status_code=303)
        profile, session = auth_pair

        form_data = await _parse_urlencoded_form(request)
        form_csrf = _first_form_value(form_data, "csrf_token")
        if not _verify_csrf_and_origin(request, session, form_csrf_token=form_csrf):
            return Response(content="CSRF or origin validation failed.", status_code=403)

        action = _first_form_value(form_data, "action").strip()
        if action == "reset_empty":
            empty_cfg = ProfileTopicsConfig(topics=[])
            save_profile_topics_config(runner.workspace_dir, profile.handle, empty_cfg)
            _open_writable_profile_store(runner).clear_profile_config_curation_error(
                profile_id=profile.profile_id
            )
            return RedirectResponse(url="/profile/topics?saved=1", status_code=303)

        models_ctx = _load_selectable_models_context(runner.workspace_dir)
        chosen_max, chosen_triage, chosen_sum, prefs_draft, pref_errors = (
            _validate_curation_preferences_form(
                form_data,
                profile=profile,
                models_ctx=models_ctx,
            )
        )

        editor_mode = _first_form_value(form_data, "editor_mode", "cards").strip()
        if editor_mode not in {"cards", "raw"}:
            editor_mode = "cards"

        validated_cfg: ProfileTopicsConfig | None = None
        topic_errors: list[str] = []
        drafts: list[_TopicCardDraft] = []
        raw_json_text = ""

        if editor_mode == "raw":
            raw_json_text = _first_form_value(form_data, "raw_json")
            try:
                parsed_doc = json.loads(raw_json_text)
            except json.JSONDecodeError as exc:
                topic_errors.append(
                    f"Malformed JSON syntax at line {exc.lineno}, column {exc.colno}: {exc.msg}."
                )
            else:
                try:
                    validated_cfg = ProfileTopicsConfig.model_validate(parsed_doc)
                except ValidationError as exc:
                    topic_errors.extend(format_validation_errors(exc))
        else:
            names = form_data.get("topic_name", [])
            intents = form_data.get("topic_intent", [])
            kw_strs = form_data.get("topic_keywords", [])
            excl_strs = form_data.get("topic_exclude_keywords", [])
            max_strs = form_data.get("topic_max_papers", [])
            count = max(
                len(names),
                len(intents),
                len(kw_strs),
                len(excl_strs),
                len(max_strs),
            )
            candidate_topics: list[dict[str, Any]] = []
            for idx in range(count):
                n_val = names[idx] if idx < len(names) else ""
                i_val = intents[idx] if idx < len(intents) else ""
                k_val = kw_strs[idx] if idx < len(kw_strs) else ""
                e_val = excl_strs[idx] if idx < len(excl_strs) else ""
                m_val = max_strs[idx] if idx < len(max_strs) else ""
                drafts.append(
                    _TopicCardDraft(
                        name=n_val,
                        intent=i_val,
                        keywords=k_val,
                        exclude_keywords=e_val,
                        max_papers=m_val,
                    )
                )
                topic_entry: dict[str, Any] = {
                    "name": n_val,
                    "intent": i_val,
                    "keywords": _split_form_keywords(k_val),
                    "exclude_keywords": _split_form_keywords(e_val),
                }
                if m_val.strip():
                    topic_entry["max_papers"] = m_val.strip()
                candidate_topics.append(topic_entry)

            candidate_doc = {"topics": candidate_topics}
            raw_json_text = json.dumps(candidate_doc, indent=2, ensure_ascii=False) + "\n"
            try:
                validated_cfg = ProfileTopicsConfig.model_validate(candidate_doc)
            except ValidationError as exc:
                topic_errors.extend(format_validation_errors(exc))

        all_errors = [*pref_errors, *topic_errors]
        if all_errors or validated_cfg is None:
            return _render_profile_topics_html(
                runner=runner,
                profile=profile,
                csrf_token=session.csrf_token,
                editor_mode=editor_mode,
                card_drafts=drafts,
                raw_json_text=raw_json_text,
                prefs_draft=prefs_draft,
                validation_errors=all_errors,
                status_code=422,
            )

        save_profile_topics_config(runner.workspace_dir, profile.handle, validated_cfg)
        write_profile_store = _open_writable_profile_store(runner)
        write_profile_store.update_profile_curation_preferences(
            profile_id=profile.profile_id,
            max_papers=chosen_max,
            triage_model_profile=chosen_triage,
            summarizer_model_profile=chosen_sum,
        )
        write_profile_store.clear_profile_config_curation_error(profile_id=profile.profile_id)
        return RedirectResponse(url="/profile/topics?saved=1", status_code=303)

    @app.post("/profile/password")
    async def post_profile_password(request: Request) -> Response:
        auth_pair = _resolve_authenticated_session(request, runner)
        if auth_pair is None:
            return RedirectResponse(url="/login?next=/profile/topics", status_code=303)
        profile, session = auth_pair

        form_data = await _parse_urlencoded_form(request)
        form_csrf = _first_form_value(form_data, "csrf_token")
        if not _verify_csrf_and_origin(request, session, form_csrf_token=form_csrf):
            return Response(content="CSRF or origin validation failed.", status_code=403)

        now = runner.clock()
        ip_addr = _client_ip(request)
        retry_after = login_throttler.retry_after_seconds(
            client_ip=ip_addr,
            handle=profile.handle,
            now=now,
        )

        def _render_pw_error(messages: list[str], *, status: int = 422, hdrs: dict[str, str] | None = None) -> HTMLResponse:
            topics_res = load_profile_topics_result(runner.workspace_dir, profile.handle)
            if topics_res.config is None:
                return _render_profile_topics_html(
                    runner=runner,
                    profile=profile,
                    csrf_token=session.csrf_token,
                    editor_mode="raw",
                    card_drafts=[],
                    raw_json_text=topics_res.raw_text,
                    recovery_error=topics_res.error,
                    password_errors=messages,
                    status_code=status,
                    headers=hdrs,
                )
            return _render_profile_topics_html(
                runner=runner,
                profile=profile,
                csrf_token=session.csrf_token,
                editor_mode="cards",
                card_drafts=_drafts_from_config(topics_res.config),
                raw_json_text=topics_res.config.to_pretty_json(),
                password_errors=messages,
                status_code=status,
                headers=hdrs,
            )

        if retry_after is not None:
            return _render_pw_error(
                [f"Too many failed password verification attempts. Try again in {retry_after}s."],
                status=429,
                hdrs={"Retry-After": str(retry_after)},
            )

        current_pw = _first_form_value(form_data, "current_password")
        new_pw = _first_form_value(form_data, "new_password")
        confirm_pw = _first_form_value(form_data, "confirm_password")

        if not current_pw or not verify_password(current_pw, profile.password_hash):
            login_throttler.record_failure(client_ip=ip_addr, handle=profile.handle, now=now)
            return _render_pw_error(["Current password is incorrect."])

        pw_errors: list[str] = []
        if len(new_pw) < _MIN_PASSWORD_LENGTH or new_pw.isspace():
            pw_errors.append(
                f"New password must be at least {_MIN_PASSWORD_LENGTH} non-whitespace characters."
            )
        if len(new_pw) > _MAX_PASSWORD_LENGTH:
            pw_errors.append(f"New password must be at most {_MAX_PASSWORD_LENGTH} characters.")
        if new_pw != confirm_pw:
            pw_errors.append("New password and confirmation do not match.")
        if new_pw and new_pw == current_pw:
            pw_errors.append("New password must differ from your current password.")

        if pw_errors:
            return _render_pw_error(pw_errors)

        login_throttler.clear_success(client_ip=ip_addr, handle=profile.handle)
        new_hash = hash_password(new_pw)
        raw_token, token_hash, new_csrf = generate_session_credentials()
        _open_writable_profile_store(runner).rotate_password_with_new_session(
            profile_id=profile.profile_id,
            password_hash=new_hash,
            session_token_hash=token_hash,
            csrf_token=new_csrf,
            now=now,
        )
        request.state.sliding_session_token = None
        redirect = RedirectResponse(url="/profile/topics?password_changed=1", status_code=303)
        redirect.set_cookie(
            key=SESSION_COOKIE_NAME,
            value=raw_token,
            max_age=SESSION_MAX_AGE_SECONDS,
            httponly=True,
            samesite="lax",
            secure=_should_use_secure_cookie(request),
            path="/",
        )
        return redirect

    @app.post("/profile/feedback")
    async def post_profile_feedback(request: Request) -> JSONResponse:
        auth_pair = _resolve_authenticated_session(request, runner)
        if auth_pair is None:
            return JSONResponse({"detail": "Authentication required."}, status_code=401)
        profile, session = auth_pair
        if not _verify_csrf_and_origin(request, session):
            return JSONResponse({"detail": "CSRF or origin validation failed."}, status_code=403)

        try:
            payload: Any = await request.json()
        except (json.JSONDecodeError, ValueError):
            return JSONResponse({"detail": "Invalid JSON request body."}, status_code=422)

        if not isinstance(payload, dict):
            return JSONResponse({"detail": "Expected JSON object."}, status_code=422)

        raw_paper_id = payload.get("paper_id")
        if not isinstance(raw_paper_id, str) or not raw_paper_id.strip():
            return JSONResponse({"detail": "Non-empty paper_id is required."}, status_code=422)
        paper_id = raw_paper_id.strip()

        if "sentiment" not in payload:
            return JSONResponse({"detail": "sentiment is required."}, status_code=422)
        raw_sentiment = payload["sentiment"]
        if raw_sentiment is not None and raw_sentiment not in {"up", "down"}:
            return JSONResponse(
                {"detail": "sentiment must be 'up', 'down', or null."},
                status_code=422,
            )
        sentiment: FeedbackSentiment | None = (
            "up" if raw_sentiment == "up" else ("down" if raw_sentiment == "down" else None)
        )

        digest_date_hint: date | None = None
        raw_hint = payload.get("digest_date")
        if raw_hint is not None:
            if not isinstance(raw_hint, str):
                return JSONResponse(
                    {"detail": "digest_date must be an ISO YYYY-MM-DD string."},
                    status_code=422,
                )
            stripped_hint = raw_hint.strip()
            if stripped_hint:
                digest_date_hint = _parse_strict_iso_date(stripped_hint)
                if digest_date_hint is None:
                    return JSONResponse(
                        {"detail": "digest_date must be a valid ISO YYYY-MM-DD date."},
                        status_code=422,
                    )

        now = runner.clock()
        write_store = _open_writable_personal_store(runner)
        try:
            resolved_sentiment, updated_at = write_store.set_feedback(
                profile_id=profile.profile_id,
                paper_id=paper_id,
                sentiment=sentiment,
                now=now,
                digest_date_hint=digest_date_hint,
            )
        except KeyError:
            return JSONResponse(
                {"detail": f"Curated Paper '{paper_id}' was not found."},
                status_code=404,
            )

        return JSONResponse(
            {
                "paper_id": paper_id,
                "sentiment": resolved_sentiment,
                "updated_at": updated_at.isoformat(),
            },
            status_code=200,
        )

    @app.get("/digests/{date_slug}.html")
    def redirect_legacy_subpath_digest(date_slug: str) -> Response:
        if _ISO_DATE_RE.fullmatch(date_slug):
            return RedirectResponse(url=f"/digests/{date_slug}", status_code=301)
        return _desert_404_response(
            heading="Invalid Archive Edition URL",
            detail="Archive edition URLs use ISO YYYY-MM-DD format.",
        )

    @app.get("/digests/{digest_date_raw}", response_class=HTMLResponse)
    def get_dated_digest(digest_date_raw: str, request: Request) -> HTMLResponse:
        parsed_date = _parse_strict_iso_date(digest_date_raw)
        if parsed_date is None:
            return _desert_404_response(
                heading="Invalid Digest Date",
                detail=f"'{digest_date_raw}' is not a valid ISO YYYY-MM-DD calendar date.",
            )
        return _render_edition_response(
            request=request,
            runner=runner,
            target_date=parsed_date,
            is_home_route=False,
        )

    @app.api_route("/pdfs/{filename}", methods=["GET", "HEAD"])
    def get_cached_pdf(filename: str) -> Response:
        if (
            not filename
            or filename.startswith(".")
            or "/" in filename
            or "\\" in filename
            or ".." in filename
            or not filename.lower().endswith(".pdf")
        ):
            return Response(status_code=404)
        pdfs_root = (runner.workspace_dir / "output" / "pdfs").resolve()
        candidate = (pdfs_root / filename).resolve()
        try:
            candidate.relative_to(pdfs_root)
        except ValueError:
            return Response(status_code=404)
        if not candidate.is_file():
            return Response(status_code=404)
        return FileResponse(
            Path(candidate),
            media_type="application/pdf",
            filename=candidate.name,
            content_disposition_type="inline",
        )

    @app.get("/{root_slug}.html")
    def redirect_legacy_root_digest(root_slug: str) -> Response:
        if _ISO_DATE_RE.fullmatch(root_slug):
            return RedirectResponse(url=f"/digests/{root_slug}", status_code=301)
        return _desert_404_response(
            heading="Page Not Found",
            detail=f"No legacy Digest page matches '/{root_slug}.html'.",
        )

    return app
