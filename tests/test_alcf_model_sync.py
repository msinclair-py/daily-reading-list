from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from daily_reading_list import HarnessRunner
from daily_reading_list.cli import main
from daily_reading_list.config import load_models_config, resolve_models_config_path
from tests.support import extract_printed_password as _extract_password
from tests.support import write_workspace_configs

FIXED_TIME = datetime(2026, 12, 22, 6, 0, tzinfo=UTC)


def _write_seed_models_json(workspace: Path) -> None:
    doc = {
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
                "auth": {"type": "alcf_globus", "service": "inference"},
            },
            "alcf-tara-old-model": {
                "label": "Old Retired Model (ALCF Tara)",
                "user_selectable": True,
                "provider": "openai_compatible",
                "model": "org/retired-model",
                "base_url": "https://inference-api.alcf.anl.gov/resource_server/tara/api/v1",
                "structured_output_mode": "prompted",
                "supports_tools": True,
                "auth": {"type": "alcf_globus", "service": "inference"},
            },
            "alcf-sophia-vllm": {
                "label": "Llama 3.1 70B Instruct (ALCF Sophia)",
                "user_selectable": True,
                "provider": "openai_compatible",
                "model": "meta-llama/Meta-Llama-3.1-70B-Instruct",
                "base_url": "https://inference-api.alcf.anl.gov/resource_server/sophia/vllm/v1",
                "structured_output_mode": "prompted",
                "supports_tools": True,
                "auth": {"type": "alcf_globus", "service": "inference"},
            },
            "openai-default": {
                "provider": "openai",
                "model": "gpt-4o-mini",
                "structured_output_mode": "auto",
                "supports_tools": True,
                "auth": {"type": "env", "env_var": "OPENAI_API_KEY"},
            },
        },
    }
    (workspace / "models.json").write_text(json.dumps(doc, indent=2), encoding="utf-8")


def test_sync_models_updates_runtime_data_models_json_preserves_keys_and_filters_non_chat(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    write_workspace_configs(
        tmp_path,
        topics=[{"name": "AI", "intent": "LLMs", "keywords": ["llm"]}],
    )
    _write_seed_models_json(tmp_path)
    repo_models_before = (tmp_path / "models.json").read_bytes()

    seen_auth_headers: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        seen_auth_headers.append(request.headers.get("authorization", ""))
        if str(request.url) == "https://inference-api.alcf.anl.gov/resource_server/list-endpoints":
            return httpx.Response(
                200,
                json={
                    "clusters": {
                        "tara": {
                            "base_url": "resource_server/tara",
                            "frameworks": {
                                "api": {
                                    "models": [
                                        "openai/gpt-oss-120b",
                                        "meta-llama/Llama-4-Maverick-17B",
                                    ],
                                    "endpoints": ["/v1/chat/completions", "/v1/responses"],
                                }
                            },
                        },
                        "minerva": {
                            "base_url": "resource_server/minerva",
                            "frameworks": {
                                "api": {
                                    "models": ["mistral-large-4-nvfp4"],
                                    "endpoints": ["/v1/chat/completions"],
                                }
                            },
                        },
                        "sophia": {
                            "base_url": "resource_server/sophia",
                            "frameworks": {
                                "vllm": {
                                    "models": [
                                        "meta-llama/Meta-Llama-3.1-70B-Instruct",
                                        "Salesforce/SFR-Embedding-Mistral",
                                        "amsc-d3/higgsInteractionNet",
                                        "genslm-test/genslm-esmc-300M-contrastive",
                                        "dinov3",
                                        "sam3",
                                    ],
                                    "endpoints": [
                                        "/v1/chat/completions",
                                        "/v1/embeddings",
                                        "/v1/segmentation",
                                    ],
                                }
                            },
                        },
                    }
                },
            )
        return httpx.Response(404)

    runner = HarnessRunner(
        workspace_dir=tmp_path,
        env={},
        http_transport=httpx.MockTransport(_handler),
        alcf_token_resolver=lambda service: f"token-for-{service}",
        clock=lambda: FIXED_TIME,
    )

    # 1. --dry-run previews without writing data/models.json
    assert main(("sync-models", "--dry-run"), runner=runner) == 0
    dry_out = capsys.readouterr().out
    assert "Dry-run preview" in dry_out
    assert not (tmp_path / "data" / "models.json").exists()

    # 2. Real sync writes data/models.json and leaves repo models.json untouched
    assert main(("sync-models",), runner=runner) == 0
    sync_out = capsys.readouterr().out
    assert "ALCF model sync complete" in sync_out

    runtime_path = tmp_path / "data" / "models.json"
    assert runtime_path.is_file()
    assert (tmp_path / "models.json").read_bytes() == repo_models_before
    assert resolve_models_config_path(tmp_path) == runtime_path
    assert seen_auth_headers == ["Bearer token-for-inference", "Bearer token-for-inference"]

    synced = load_models_config(runtime_path)
    # Existing Tara & Sophia keys/labels preserved; retired Tara model pruned; new models added
    assert "alcf-tara" in synced.profiles
    assert synced.profiles["alcf-tara"].label == "GPT-OSS 120B (ALCF Tara)"
    assert "alcf-sophia-vllm" in synced.profiles
    assert synced.profiles["alcf-sophia-vllm"].label == "Llama 3.1 70B Instruct (ALCF Sophia)"
    assert "alcf-tara-old-model" not in synced.profiles
    assert "alcf-tara-llama-4-maverick-17b" in synced.profiles
    assert "alcf-minerva-mistral-large-4-nvfp4" in synced.profiles
    # Non-chat / embedding / scientific-classifier / segmentation models filtered out
    for forbidden in ("sfr-embedding", "higgs", "genslm", "dinov3", "sam3"):
        assert not any(forbidden in key for key in synced.profiles)
    # Non-ALCF profile preserved untouched
    assert "openai-default" in synced.profiles

    # 3. Web UI (/admin) dynamically picks up newly synced data/models.json
    assert main(("profile", "create", "msinclair", "--admin"), runner=runner) == 0
    admin_pw = _extract_password(capsys.readouterr().out)
    client = TestClient(runner.create_web_app(), base_url="http://127.0.0.1:8000")
    assert (
        client.post(
            "/login",
            data={"handle": "msinclair", "password": admin_pw, "next": "/admin"},
            follow_redirects=False,
        ).status_code
        == 303
    )
    admin_html = client.get("/admin").text
    assert 'value="alcf-tara-llama-4-maverick-17b"' in admin_html
    assert 'value="alcf-tara-old-model"' not in admin_html


def test_sync_models_fails_cleanly_on_auth_rejection_or_outage(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _write_seed_models_json(tmp_path)

    # 401 -> surfaces actionable alcf-tokens login error and does not write data/models.json
    auth_runner = HarnessRunner(
        workspace_dir=tmp_path,
        env={},
        http_transport=httpx.MockTransport(lambda req: httpx.Response(401, text="Unauthorized")),
        alcf_token_resolver=lambda service: "expired-token",
        clock=lambda: FIXED_TIME,
    )
    assert main(("sync-models",), runner=auth_runner) == 1
    err = capsys.readouterr().err
    assert "alcf-tokens login inference" in err
    assert not (tmp_path / "data" / "models.json").exists()

    # 503 -> fails cleanly without writing data/models.json
    outage_runner = HarnessRunner(
        workspace_dir=tmp_path,
        env={},
        http_transport=httpx.MockTransport(lambda req: httpx.Response(503, text="Down")),
        alcf_token_resolver=lambda service: "valid-token",
        clock=lambda: FIXED_TIME,
    )
    assert main(("sync-models",), runner=outage_runner) == 1
    err2 = capsys.readouterr().err
    assert "Failed to query ALCF inference endpoints" in err2
    assert not (tmp_path / "data" / "models.json").exists()
