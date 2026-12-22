from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic_ai.messages import ModelMessage, ModelResponse
from pydantic_ai.models import Model
from pydantic_ai.models.function import AgentInfo, FunctionModel

from daily_reading_list import HarnessRunner
from daily_reading_list.cli import main
from daily_reading_list.config import ModelProfile
from tests.support import (
    StubModelHarness,
    arxiv_entry,
    build_arxiv_atom_feed,
    multi_source_transport,
    recording_arxiv_transport,
    write_workspace_configs,
)
from tests.support import extract_csrf_token as _extract_csrf
from tests.support import extract_printed_password as _extract_password

FIXED_TIME = datetime(2026, 12, 22, 10, 0, tzinfo=UTC)


def _write_multi_model_config(workspace: Path) -> None:
    models_doc = {
        "active_profile": "alcf-tara",
        "triage_profile": None,
        "summarizer_profile": None,
        "profiles": {
            "alcf-tara": {
                "label": "GPT-OSS 120B (ALCF Tara)",
                "user_selectable": True,
                "provider": "openai_compatible",
                "model": "openai/gpt-oss-120b",
                "base_url": "https://inference-api.alcf.anl.gov/resource_server/tara/api/v1",
                "structured_output_mode": "prompted",
                "supports_tools": True,
                "auth": {"type": "env", "env_var": "ALCF_KEY"},
            },
            "alcf-tara-mistral": {
                "label": "Mistral Large 4 (ALCF Tara)",
                "user_selectable": True,
                "provider": "openai_compatible",
                "model": "mistral-large-4",
                "base_url": "https://inference-api.alcf.anl.gov/resource_server/tara/api/v1",
                "structured_output_mode": "prompted",
                "supports_tools": True,
                "auth": {"type": "env", "env_var": "ALCF_KEY"},
            },
            "openai-default": {
                "provider": "openai",
                "model": "gpt-4o-mini",
                "user_selectable": False,
                "structured_output_mode": "auto",
                "supports_tools": True,
                "auth": {"type": "env", "env_var": "OPENAI_API_KEY"},
            },
            "anthropic-default": {
                "provider": "anthropic",
                "model": "claude-sonnet-5-5",
                "user_selectable": False,
                "structured_output_mode": "auto",
                "supports_tools": True,
                "auth": {"type": "env", "env_var": "ANTHROPIC_API_KEY"},
            },
        },
    }
    (workspace / "models.json").write_text(json.dumps(models_doc, indent=2), encoding="utf-8")


def test_cli_profile_role_management_and_legacy_db_migration(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    runner = HarnessRunner(workspace_dir=tmp_path, env={}, clock=lambda: FIXED_TIME)

    # Create admin via --admin flag and reader via default
    assert (
        main(
            ("profile", "create", "msinclair", "--display-name", "M. Sinclair", "--admin"),
            runner=runner,
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "role=admin" in out

    assert main(("profile", "create", "alice"), runner=runner) == 0
    out = capsys.readouterr().out
    assert "role=reader" in out

    # `profile list` shows ROLE column values
    assert main(("profile", "list"), runner=runner) == 0
    list_out = capsys.readouterr().out
    assert "ROLE" in list_out
    assert "admin" in list_out
    assert "reader" in list_out

    # Promote and demote via `profile set-role`
    assert main(("profile", "set-role", "alice", "admin"), runner=runner) == 0
    assert "admin" in capsys.readouterr().out
    assert main(("profile", "set-role", "alice", "reader"), runner=runner) == 0
    assert "reader" in capsys.readouterr().out

    # Unknown handle fails cleanly
    assert main(("profile", "set-role", "nobody", "admin"), runner=runner) != 0
    assert "not found" in capsys.readouterr().err.lower()

    # Legacy SQLite DB without `role` column or `site_settings` table migrates cleanly
    legacy_dir = tmp_path / "legacy"
    legacy_db = legacy_dir / "data" / "digests.sqlite3"
    legacy_db.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(legacy_db) as conn:
        conn.execute(
            """
            CREATE TABLE profiles (
                profile_id TEXT PRIMARY KEY,
                handle TEXT NOT NULL UNIQUE,
                display_name TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                status TEXT NOT NULL CHECK (status IN ('active', 'disabled')),
                default_layout TEXT NOT NULL DEFAULT 'workbench',
                created_at TEXT NOT NULL,
                last_login_at TEXT,
                last_curation_status TEXT,
                last_curation_error TEXT,
                last_curated_at TEXT
            )
            """
        )
        conn.execute(
            """
            INSERT INTO profiles (
                profile_id, handle, display_name, password_hash, status, default_layout, created_at
            )
            VALUES ('prof_legacy', 'msinclair', 'M. Sinclair', 'scrypt$16384$8$1$aa$bb',
                    'active', 'workbench', ?)
            """,
            (FIXED_TIME.isoformat(),),
        )
    legacy_runner = HarnessRunner(workspace_dir=legacy_dir, env={}, clock=lambda: FIXED_TIME)
    promoted = legacy_runner.set_profile_role("msinclair", role="admin")
    assert promoted.is_admin is True


def test_admin_web_access_top_bar_links_and_shared_model_crud(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    write_workspace_configs(
        tmp_path,
        topics=[
            {
                "name": "Drug Discovery",
                "intent": "Molecular docking and ligand screening.",
                "keywords": ["molecular docking"],
            }
        ],
    )
    _write_multi_model_config(tmp_path)

    runner = HarnessRunner(workspace_dir=tmp_path, env={}, clock=lambda: FIXED_TIME)
    assert main(("profile", "create", "msinclair", "--admin"), runner=runner) == 0
    admin_pw = _extract_password(capsys.readouterr().out)
    assert main(("profile", "create", "alice"), runner=runner) == 0
    reader_pw = _extract_password(capsys.readouterr().out)

    app = runner.create_web_app()

    # 1. Unauthenticated /admin redirects to /login?next=/admin
    anon_client = TestClient(app, base_url="http://127.0.0.1:8000")
    resp = anon_client.get("/admin", follow_redirects=False)
    assert resp.status_code == 303
    assert resp.headers["location"] == "/login?next=/admin"
    assert anon_client.post("/admin/shared-models", follow_redirects=False).status_code == 303

    # 2. Reader profile does NOT see /admin link and receives 403 on GET & POST
    reader_client = TestClient(app, base_url="http://127.0.0.1:8000")
    assert (
        reader_client.post(
            "/login",
            data={"handle": "alice", "password": reader_pw, "next": "/"},
            follow_redirects=False,
        ).status_code
        == 303
    )
    assert 'href="/admin"' not in reader_client.get("/").text
    assert 'href="/admin"' not in reader_client.get("/profile/topics").text
    assert reader_client.get("/admin").status_code == 403
    assert reader_client.post("/admin/shared-models").status_code == 403

    # 3. Admin profile sees /admin link in top bars and can manage all models from models.json
    admin_client = TestClient(app, base_url="http://127.0.0.1:8000")
    assert (
        admin_client.post(
            "/login",
            data={"handle": "msinclair", "password": admin_pw, "next": "/admin"},
            follow_redirects=False,
        ).status_code
        == 303
    )
    home_html = admin_client.get("/").text
    assert home_html.count('href="/admin"') >= 2  # Workbench rail + Sonora Field Grid top bar
    assert 'href="/admin"' in admin_client.get("/profile/topics").text

    admin_page = admin_client.get("/admin")
    assert admin_page.status_code == 200
    # Lists BOTH user_selectable and admin-only models from models.json
    assert 'value="alcf-tara"' in admin_page.text
    assert 'value="alcf-tara-mistral"' in admin_page.text
    assert 'value="openai-default"' in admin_page.text
    assert 'value="anthropic-default"' in admin_page.text
    csrf = _extract_csrf(admin_page.text)

    # Reject missing/invalid CSRF
    assert (
        admin_client.post(
            "/admin/shared-models",
            data={
                "csrf_token": "wrong-token",
                "shared_triage_model_profile": "anthropic-default",
                "shared_summarizer_model_profile": "openai-default",
            },
            follow_redirects=False,
        ).status_code
        == 403
    )

    # Reject unknown model name with 422
    bad_resp = admin_client.post(
        "/admin/shared-models",
        data={
            "csrf_token": csrf,
            "shared_triage_model_profile": "nonexistent-model",
            "shared_summarizer_model_profile": "",
        },
        follow_redirects=False,
    )
    assert bad_resp.status_code == 422
    assert "nonexistent-model" in bad_resp.text

    # Save valid admin-only models for Shared Digest
    save_resp = admin_client.post(
        "/admin/shared-models",
        data={
            "csrf_token": csrf,
            "shared_triage_model_profile": "anthropic-default",
            "shared_summarizer_model_profile": "openai-default",
        },
        follow_redirects=False,
    )
    assert save_resp.status_code == 303
    assert save_resp.headers["location"] == "/admin?saved=1"

    reloaded = admin_client.get("/admin?saved=1")
    assert reloaded.status_code == 200
    assert "Shared Digest Models Saved" in reloaded.text
    assert "by @msinclair" in reloaded.text

    # Reset back to models.json defaults
    reset_resp = admin_client.post(
        "/admin/shared-models",
        data={"csrf_token": csrf, "action": "reset_defaults"},
        follow_redirects=False,
    )
    assert reset_resp.status_code == 303
    saved_settings = runner._open_digest_store(read_only=True).get_shared_digest_model_settings()
    assert saved_settings.triage_model_profile is None
    assert saved_settings.summarizer_model_profile is None


def test_shared_digest_admin_override_affects_only_shared_digest_and_falls_back_safely(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    write_workspace_configs(
        tmp_path,
        topics=[
            {
                "name": "Drug Discovery",
                "intent": "Molecular docking and ligand screening.",
                "keywords": ["molecular docking"],
            }
        ],
    )
    _write_multi_model_config(tmp_path)

    # Create admin (msinclair) and reader (alice) with Personal Topic and default (None) models
    env = {
        "ALCF_KEY": "secret-alcf",
        "OPENAI_API_KEY": "secret-openai",
        "ANTHROPIC_API_KEY": "secret-anthropic",
    }
    setup_runner = HarnessRunner(workspace_dir=tmp_path, env=env, clock=lambda: FIXED_TIME)
    assert main(("profile", "create", "msinclair", "--admin"), runner=setup_runner) == 0
    capsys.readouterr()
    assert main(("profile", "create", "alice"), runner=setup_runner) == 0
    capsys.readouterr()

    alice_topics = tmp_path / "data" / "profiles" / "alice" / "topics.json"
    alice_topics.write_text(
        json.dumps(
            {
                "topics": [
                    {
                        "name": "Membrane Permeation",
                        "intent": "Cyclic peptide lipid bilayer permeation.",
                        "keywords": ["lipid bilayer"],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    # Persist admin override for Shared Digest only
    setup_runner._open_digest_store(read_only=False).update_shared_digest_model_settings(
        triage_model_profile="anthropic-default",
        summarizer_model_profile="openai-default",
        updated_at=FIXED_TIME,
        updated_by_handle="msinclair",
    )

    # Track which model profile is invoked for each stage/call
    calls_by_model: list[tuple[str, str]] = []
    stub_harness = StubModelHarness()

    def tracking_model_resolver(profile: ModelProfile, api_key: str) -> Model:
        inner = stub_harness.resolve(profile, api_key)
        assert isinstance(inner, FunctionModel)
        inner_fn = inner.function
        assert inner_fn is not None

        def _wrapped(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            joined = str(messages)
            kind = "triage" if "candidate_papers" in joined else "summarizer"
            calls_by_model.append((profile.model, kind))
            result = inner_fn(messages, info)
            assert isinstance(result, ModelResponse)
            return result

        return FunctionModel(_wrapped)

    shared_paper = arxiv_entry(
        arxiv_id_with_version="2612.01001v1",
        title="Fast Molecular Docking for Lead Discovery",
        authors=["A. Researcher"],
        summary="A molecular docking benchmark for small-molecule ligands.",
        published="2026-12-21T12:00:00Z",
    )
    personal_paper = arxiv_entry(
        arxiv_id_with_version="2612.01002v1",
        title="Cyclic Peptide Lipid Bilayer Permeation",
        authors=["B. Scientist"],
        summary="Enhanced sampling of cyclic peptide permeation across a lipid bilayer.",
        published="2026-12-21T14:00:00Z",
    )
    def _arxiv_handler(request: httpx.Request) -> httpx.Response:
        query = str(request.url)
        if "lipid" in query.lower():
            feed = build_arxiv_atom_feed([personal_paper])
        else:
            feed = build_arxiv_atom_feed([shared_paper])
        return httpx.Response(200, text=feed, headers={"content-type": "application/atom+xml"})

    transport = multi_source_transport(arxiv=_arxiv_handler)

    runner = HarnessRunner(
        workspace_dir=tmp_path,
        env=env,
        http_transport=transport,
        model_resolver=tracking_model_resolver,
        clock=lambda: FIXED_TIME,
    )
    runner.run()

    # Shared Digest used anthropic-default (claude-sonnet-5-5) for Triage and openai-default (gpt-4o-mini) for Summarizer;
    # Alice's Personal Digest (with Site Default) still used models.json's active_profile (openai/gpt-oss-120b)!
    assert ("claude-sonnet-5-5", "triage") in calls_by_model
    assert ("gpt-4o-mini", "summarizer") in calls_by_model
    assert ("openai/gpt-oss-120b", "triage") in calls_by_model
    assert ("openai/gpt-oss-120b", "summarizer") in calls_by_model

    # Verify stale override falls back cleanly to models.json default with a warning
    setup_runner._open_digest_store(read_only=False).update_shared_digest_model_settings(
        triage_model_profile="removed-model-key",
        summarizer_model_profile=None,
        updated_at=FIXED_TIME,
        updated_by_handle="msinclair",
    )
    next_day = datetime(2026, 12, 23, 10, 0, tzinfo=UTC)
    next_day_paper = arxiv_entry(
        arxiv_id_with_version="2612.02001v1",
        title="Next-Day Molecular Docking Update",
        authors=["C. Author"],
        summary="Improved molecular docking scoring function.",
        published="2026-12-22T18:00:00Z",
    )
    runner_day2 = HarnessRunner(
        workspace_dir=tmp_path,
        env=env,
        http_transport=recording_arxiv_transport(
            build_arxiv_atom_feed([next_day_paper]),
        ),
        model_resolver=stub_harness.resolve,
        clock=lambda: next_day,
    )
    runner_day2.run()
    day2_digest = runner_day2._open_digest_store(read_only=True).load_digest(next_day.date())
    assert any("removed-model-key" in w for w in day2_digest.warnings)
