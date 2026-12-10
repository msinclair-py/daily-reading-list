"""Shared end-to-end test fixtures for the top-level HarnessRunner / CLI seam."""

from __future__ import annotations

import html
import json
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from pydantic_ai.messages import ModelMessage, ModelRequest, UserPromptPart

FIXED_NOW = datetime(2026, 12, 9, 14, 0, tzinfo=UTC)


def extract_initial_user_prompt(messages: list[ModelMessage]) -> str:
    for message in messages:
        if isinstance(message, ModelRequest):
            for part in message.parts:
                if isinstance(part, UserPromptPart) and isinstance(part.content, str):
                    return part.content
    return ""


def empty_scholarly_source_response(request: httpx.Request) -> httpx.Response:
    if request.url.host == "api.openalex.org":
        return httpx.Response(200, json={"results": []})
    if request.url.host == "www.ebi.ac.uk":
        return httpx.Response(200, json={"resultList": {"result": []}})
    return httpx.Response(404)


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
