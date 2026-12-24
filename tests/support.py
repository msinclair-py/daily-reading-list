"""Shared end-to-end test fixtures for the top-level HarnessRunner / CLI seam."""

from __future__ import annotations

import html
import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from fastapi.testclient import TestClient
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai.models import Model
from pydantic_ai.models.function import AgentInfo, FunctionModel

from daily_reading_list import HarnessRunner
from daily_reading_list.cli import main
from daily_reading_list.config import ModelProfile, ModelResolver
from daily_reading_list.os_hooks import OsHooks
from daily_reading_list.profile_store import SqliteProfileStore

FIXED_NOW = datetime(2026, 12, 9, 14, 0, tzinfo=UTC)


def extract_initial_user_prompt(messages: list[ModelMessage]) -> str:
    for message in messages:
        if isinstance(message, ModelRequest):
            for part in message.parts:
                if isinstance(part, UserPromptPart) and isinstance(part.content, str):
                    return part.content
    return ""


def extract_printed_password(stdout: str) -> str:
    for line in stdout.splitlines():
        if "password" in line.lower() and ":" in line:
            candidate = line.split(":", maxsplit=1)[1].strip()
            if candidate:
                return candidate
    msg = f"No printed password found in CLI stdout:\n{stdout}"
    raise AssertionError(msg)


def extract_csrf_token(html_text: str) -> str:
    data_match = re.search(r'data-csrf-token="([^"]+)"', html_text)
    if data_match is not None:
        return data_match.group(1)
    input_match = re.search(r'name="csrf_token"\s+value="([^"]+)"', html_text)
    if input_match is not None:
        return input_match.group(1)
    msg = "CSRF token not found in rendered HTML."
    raise AssertionError(msg)


def extract_brief_card_html(rendered_html: str, title: str) -> str:
    target = title if title in rendered_html else html.escape(title)
    before_title, after_title = rendered_html.split(target, maxsplit=1)
    card_prefix = before_title.rsplit('<article class="paper-card flip-scene"', maxsplit=1)[1]
    card_suffix = after_title.split("</article>", maxsplit=1)[0]
    return f'<article class="paper-card flip-scene"{card_prefix}{target}{card_suffix}</article>'


def fetch_live_html(
    workspace_dir: Path,
    path: str = "/",
    *,
    runner: HarnessRunner | None = None,
    client: TestClient | None = None,
) -> str:
    active_client = client
    if active_client is None:
        active_runner = (
            runner
            if runner is not None
            else HarnessRunner(workspace_dir=workspace_dir, env={})
        )
        active_client = TestClient(
            active_runner.create_web_app(),
            base_url="http://127.0.0.1:8000",
        )
    response = active_client.get(path)
    assert response.status_code == 200, (
        f"Expected HTTP 200 on {path}, received {response.status_code}"
    )
    return response.text


def make_authenticated_client(
    workspace_dir: Path,
    *,
    handle: str = "test_operator",
    runner: HarnessRunner | None = None,
) -> TestClient:
    active_runner = (
        runner
        if runner is not None
        else HarnessRunner(workspace_dir=workspace_dir, env={})
    )
    store = SqliteProfileStore(workspace_dir / "data" / "digests.sqlite3")
    if store.find_profile_by_handle(handle) is None:
        _, password = active_runner.create_profile(handle)
    else:
        _, password = active_runner.reset_profile_password(handle)

    client = TestClient(
        active_runner.create_web_app(),
        base_url="http://127.0.0.1:8000",
    )
    login_post = client.post(
        "/login",
        data={
            "handle": handle,
            "password": password,
            "next": "/",
        },
        headers={"Origin": "http://127.0.0.1:8000"},
        follow_redirects=False,
    )
    assert login_post.status_code == 303
    return client


def _is_openalex_works_request(request: httpx.Request) -> bool:
    return request.url.host == "api.openalex.org" and request.url.path == "/works"


def _is_europe_pmc_search_request(request: httpx.Request) -> bool:
    return (
        request.url.host == "www.ebi.ac.uk"
        and request.url.path == "/europepmc/webservices/rest/search"
    )


def empty_scholarly_source_response(request: httpx.Request) -> httpx.Response:
    if _is_openalex_works_request(request):
        return httpx.Response(200, json={"results": []})
    if _is_europe_pmc_search_request(request):
        return httpx.Response(200, json={"resultList": {"result": []}})
    return httpx.Response(404)


RequestHandler = Callable[[httpx.Request], httpx.Response]


def multi_source_transport(
    *,
    arxiv: RequestHandler | None = None,
    openalex: RequestHandler | None = None,
    europe_pmc: RequestHandler | None = None,
    feeds: Mapping[str, RequestHandler] | None = None,
    extra: RequestHandler | None = None,
) -> httpx.MockTransport:
    feed_handlers = dict(feeds) if feeds is not None else {}

    def _dispatch(request: httpx.Request) -> httpx.Response:
        url_str = str(request.url)
        if url_str in feed_handlers:
            return feed_handlers[url_str](request)
        if request.url.host == "export.arxiv.org":
            if arxiv is not None:
                return arxiv(request)
            return httpx.Response(200, text=build_arxiv_atom_feed([]))
        if _is_openalex_works_request(request):
            if openalex is not None:
                return openalex(request)
            return empty_scholarly_source_response(request)
        if _is_europe_pmc_search_request(request):
            if europe_pmc is not None:
                return europe_pmc(request)
            return empty_scholarly_source_response(request)
        if extra is not None:
            return extra(request)
        return httpx.Response(404)

    return httpx.MockTransport(_dispatch)


@dataclass
class RecordingOsHooks:
    """In-memory OS scheduler and desktop alert hook adapter confined to a temporary directory."""

    launch_agents_dir: Path = field(
        default_factory=lambda: Path("/nonexistent-test-launch-agents")
    )
    loaded_labels: set[str] = field(default_factory=set)
    load_calls: list[tuple[str, Path]] = field(default_factory=list)
    unload_calls: list[str] = field(default_factory=list)
    notifications: list[tuple[str, str]] = field(default_factory=list)

    def launchd_load(self, plist_path: Path, *, label: str) -> None:
        self.load_calls.append((label, plist_path))
        self.loaded_labels.add(label)

    def launchd_unload(self, *, label: str) -> None:
        self.unload_calls.append(label)
        self.loaded_labels.discard(label)

    def launchd_is_loaded(self, *, label: str) -> bool:
        return label in self.loaded_labels

    def notify_failure(self, *, title: str, message: str) -> None:
        self.notifications.append((title, message))


@dataclass
class StubModelHarness:
    scores_by_id: Mapping[str, int] = field(default_factory=dict)
    scores_by_title: Mapping[str, int] = field(default_factory=dict)
    matched_topics_by_id: Mapping[str, Sequence[str]] = field(default_factory=dict)
    default_score: int = 8
    first_try_invalid_topic: Mapping[str, str] = field(default_factory=dict)
    first_try_duplicate_ids: set[str] = field(default_factory=set)
    first_try_omit_ids: set[str] = field(default_factory=set)
    triage_id_decorator: Callable[[str], str] = lambda pid: pid
    summary_builder: Callable[[dict[str, Any]], dict[str, Any]] | None = None
    resolved_profiles: list[tuple[str, str, str | None, str]] = field(default_factory=list)
    triage_batches: list[list[str]] = field(default_factory=list)
    triage_candidate_batches: list[list[dict[str, Any]]] = field(default_factory=list)
    triage_prompts: list[str] = field(default_factory=list)
    triage_retries: int = 0
    summarizer_calls: list[tuple[int, str]] = field(default_factory=list)
    summarized_titles: list[str] = field(default_factory=list)

    def _score_for(self, candidate: Mapping[str, Any]) -> int:
        paper_id = str(candidate["paper_id"])
        if paper_id in self.scores_by_id:
            return self.scores_by_id[paper_id]
        title = str(candidate["title"])
        if title in self.scores_by_title:
            return self.scores_by_title[title]
        return self.default_score

    def resolve(self, profile: ModelProfile, api_key: str) -> Model:
        self.resolved_profiles.append(
            (profile.provider, profile.model, profile.base_url, api_key)
        )

        def _emit_structured(args: dict[str, Any]) -> ModelResponse:
            if info_holder["output_tools"]:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name=info_holder["output_tools"][0].name,
                            args=args,
                        )
                    ]
                )
            return ModelResponse(parts=[TextPart(content=json.dumps(args))])

        info_holder: dict[str, Any] = {"output_tools": []}

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            raw_prompt = extract_initial_user_prompt(messages)
            prompt_data = json.loads(raw_prompt)
            info_holder["output_tools"] = list(info.output_tools)

            if "finalist_papers" in prompt_data:
                finalists: list[dict[str, Any]] = prompt_data["finalist_papers"]
                rankings: list[dict[str, Any]] = []
                for idx, item in enumerate(finalists, start=1):
                    rankings.append(
                        {
                            "paper_id": self.triage_id_decorator(item["paper_id"]),
                            "rank": idx,
                            "topical_fit": int(item.get("pass1_topical_fit", 8)),
                            "quality_and_novelty": int(item.get("pass1_quality_and_novelty", 8)),
                            "vetoed": False,
                            "rationale": f"Comparative rank #{idx} for {item['paper_id']}.",
                        }
                    )
                return _emit_structured({"rankings": rankings})

            if "candidate_papers" in prompt_data:
                is_retry = len(messages) > 1
                candidates: list[dict[str, Any]] = prompt_data["candidate_papers"]
                if is_retry:
                    self.triage_retries += 1
                else:
                    self.triage_prompts.append(raw_prompt)
                    self.triage_batches.append([item["paper_id"] for item in candidates])
                    self.triage_candidate_batches.append(candidates)

                assessments: list[dict[str, Any]] = []
                for item in candidates:
                    if not is_retry and item["paper_id"] in self.first_try_omit_ids:
                        continue
                    resolved_topics = (
                        [self.first_try_invalid_topic[item["paper_id"]]]
                        if not is_retry and item["paper_id"] in self.first_try_invalid_topic
                        else list(
                            self.matched_topics_by_id.get(
                                item["paper_id"],
                                item["candidate_topics"],
                            )
                        )
                    )
                    if (
                        not is_retry
                        and item["paper_id"] in self.first_try_duplicate_ids
                        and len(resolved_topics) >= 2
                    ):
                        for single_topic in resolved_topics:
                            assessments.append(
                                {
                                    "paper_id": self.triage_id_decorator(item["paper_id"]),
                                    "relevance_score": self._score_for(item),
                                    "matched_topics": [single_topic],
                                    "rationale": f"Split assessment for {item['paper_id']}.",
                                }
                            )
                    else:
                        assessments.append(
                            {
                                "paper_id": self.triage_id_decorator(item["paper_id"]),
                                "relevance_score": self._score_for(item),
                                "matched_topics": resolved_topics,
                                "rationale": f"Evaluated {item['paper_id']} against Topic intent.",
                            }
                        )
                return _emit_structured({"assessments": assessments})

            paper = prompt_data["paper"]
            basis = str(prompt_data.get("synthesis_basis") or "Abstract Only")
            topic_names = ", ".join(t["name"] for t in prompt_data["matched_topics"])
            self.summarizer_calls.append((len(messages), paper["paper_id"]))
            self.summarized_titles.append(paper["title"])
            payload = (
                self.summary_builder(paper)
                if self.summary_builder is not None
                else {
                    "brief": {
                        "takeaway": f"Takeaway hook for {paper['title']}: {paper['abstract']}"
                    },
                    "extended_summary": {
                        "problem_and_motivation": f"Problem framing for {paper['title']}.",
                        "methodology_and_approach": "Controlled mathematical formulation.",
                        "key_findings": f"Findings reported in {paper['source']}.",
                        "limitations_and_caveats": (
                            "Evaluated across full-text sections; empirical scope limited to benchmark regime."
                            if basis == "Full Text"
                            else "Synthesized from Abstract Only without full text."
                        ),
                        "topic_relevance": f"Advances {topic_names}.",
                    },
                }
            )
            return _emit_structured(payload)

        return FunctionModel(respond)


def run_harness_cli(
    workspace_dir: Path,
    *,
    transport: httpx.BaseTransport,
    stub_model: StubModelHarness | None = None,
    model_resolver: ModelResolver | None = None,
    argv: Sequence[str] = ("run",),
    env: Mapping[str, str] | None = None,
    now: datetime = FIXED_NOW,
    os_hooks: OsHooks | None = None,
) -> int:
    effective_env = {"OPENAI_API_KEY": "sk-key"} if env is None else env
    resolved_adapter = (
        model_resolver
        if model_resolver is not None
        else (stub_model.resolve if stub_model is not None else None)
    )
    active_os_hooks = os_hooks if os_hooks is not None else RecordingOsHooks()
    runner = HarnessRunner(
        workspace_dir=workspace_dir,
        env=effective_env,
        http_transport=transport,
        model_resolver=resolved_adapter,
        clock=lambda: now,
        os_hooks=active_os_hooks,
    )
    return main(argv, runner=runner)


def recording_arxiv_transport(
    xml_text: str,
    captured: list[httpx.Request] | None = None,
) -> httpx.MockTransport:
    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.host != "export.arxiv.org":
            return empty_scholarly_source_response(request)
        if captured is not None:
            captured.append(request)
        return httpx.Response(
            200,
            text=xml_text,
            headers={"content-type": "application/atom+xml"},
        )

    return httpx.MockTransport(_handler)


def build_arxiv_atom_feed(entries_xml: list[str]) -> str:
    joined_entries = "\n".join(entries_xml)
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
  <title>ArXiv Query</title>
  <id>http://arxiv.org/api/test</id>
  <updated>2026-12-09T14:00:00Z</updated>
  {joined_entries}
</feed>
"""


def arxiv_entry(
    *,
    arxiv_id_with_version: str,
    title: str,
    authors: list[str],
    published: str,
    summary: str,
    updated: str | None = None,
) -> str:
    authors_xml = "\n".join(
        f"    <author><name>{html.escape(author)}</name></author>" for author in authors
    )
    updated_ts = updated or published
    return f"""  <entry>
    <id>http://arxiv.org/abs/{arxiv_id_with_version}</id>
    <updated>{updated_ts}</updated>
    <published>{published}</published>
    <title>{html.escape(title)}</title>
    <summary>{html.escape(summary)}</summary>
{authors_xml}
    <link href="http://arxiv.org/abs/{arxiv_id_with_version}" rel="alternate" type="text/html"/>
    <link title="pdf" href="http://arxiv.org/pdf/{arxiv_id_with_version}" rel="related" type="application/pdf"/>
  </entry>"""


def single_paper_arxiv_transport(*, arxiv_id: str, title: str) -> httpx.MockTransport:
    feed_xml = build_arxiv_atom_feed(
        [
            arxiv_entry(
                arxiv_id_with_version=f"{arxiv_id}v1",
                title=title,
                authors=["Ada Lovelace"],
                published="2026-12-08T18:00:00Z",
                summary=(
                    "Demonstrates bounded multi-provider evaluation for scientific literature Digests."
                ),
            )
        ]
    )
    return recording_arxiv_transport(feed_xml)


def write_workspace_configs(
    workspace_dir: Path,
    *,
    topics: list[dict[str, Any]],
    settings: Mapping[str, Any] | None = None,
    models_config: Mapping[str, Any] | None = None,
) -> None:
    workspace_dir.mkdir(parents=True, exist_ok=True)
    topics_doc: dict[str, Any] = {"topics": topics}
    if settings is not None:
        topics_doc["settings"] = dict(settings)
    (workspace_dir / "topics.json").write_text(json.dumps(topics_doc), encoding="utf-8")

    default_models_doc: dict[str, Any] = {
        "active_profile": "default",
        "profiles": {
            "default": {
                "provider": "openai",
                "model": "gpt-4o-mini",
                "auth": {"type": "env", "env_var": "OPENAI_API_KEY"},
            }
        },
    }
    (workspace_dir / "models.json").write_text(
        json.dumps(dict(models_config) if models_config is not None else default_models_doc),
        encoding="utf-8",
    )
