from __future__ import annotations

import configparser
from pathlib import Path

from daily_reading_list.config import OPENALEX_MAILTO_ENV_VAR
from daily_reading_list.diagnostics import ALERT_WEBHOOK_URL_ENV_VAR


def test_lightsail_deploy_templates_align_with_runtime_env_vars_and_static_output_boundary() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    deploy_dir = repo_root / "deploy"

    service_path = deploy_dir / "daily-reading-list.service"
    web_service_path = deploy_dir / "daily-reading-list-web.service"
    timer_path = deploy_dir / "daily-reading-list.timer"
    sync_service_path = deploy_dir / "daily-reading-list-sync-models.service"
    sync_timer_path = deploy_dir / "daily-reading-list-sync-models.timer"
    caddyfile_path = deploy_dir / "Caddyfile"
    env_example_path = deploy_dir / "daily-reading-list.env.example"
    readme_path = deploy_dir / "README.md"

    for expected_file in (
        service_path,
        web_service_path,
        timer_path,
        sync_service_path,
        sync_timer_path,
        caddyfile_path,
        env_example_path,
        readme_path,
    ):
        assert expected_file.is_file(), f"Missing deploy artifact: {expected_file}"

    service_cfg = configparser.ConfigParser(interpolation=None)
    service_cfg.read_string(service_path.read_text(encoding="utf-8"))
    assert service_cfg.get("Service", "Type") == "oneshot"
    assert service_cfg.get("Service", "WorkingDirectory") == "/srv/daily-reading-list"
    exec_start = service_cfg.get("Service", "ExecStart")
    assert "uv run" in exec_start
    assert "--no-dev" in exec_start
    assert "--frozen" in exec_start
    assert "daily-reading-list run" in exec_start
    service_env = service_cfg.get("Service", "Environment")
    assert "PYDANTIC_AI_NO_BANNER=1" in service_env
    assert "UV_NO_PROGRESS=1" in service_env
    assert service_cfg.get("Service", "EnvironmentFile") == "-/etc/daily-reading-list/daily-reading-list.env"

    web_cfg = configparser.ConfigParser(interpolation=None)
    web_cfg.read_string(web_service_path.read_text(encoding="utf-8"))
    assert web_cfg.get("Service", "Type") == "simple"
    assert web_cfg.get("Service", "User") == "ubuntu"
    assert web_cfg.get("Service", "Group") == "ubuntu"
    assert web_cfg.get("Service", "WorkingDirectory") == "/srv/daily-reading-list"
    web_exec_start = web_cfg.get("Service", "ExecStart")
    assert "uv run" in web_exec_start
    assert "--no-dev" in web_exec_start
    assert "--frozen" in web_exec_start
    assert "daily-reading-list serve --host 127.0.0.1 --port 8000" in web_exec_start
    assert web_cfg.get("Service", "Restart") == "on-failure"
    assert web_cfg.get("Service", "EnvironmentFile") == "-/etc/daily-reading-list/daily-reading-list.env"
    assert web_cfg.get("Install", "WantedBy") == "multi-user.target"

    timer_cfg = configparser.ConfigParser(interpolation=None)
    timer_cfg.read_string(timer_path.read_text(encoding="utf-8"))
    assert timer_cfg.get("Timer", "OnCalendar") == "*-*-* 07:00:00"
    assert timer_cfg.get("Timer", "Persistent") == "true"
    assert timer_cfg.get("Timer", "Unit") == "daily-reading-list.service"
    assert timer_cfg.get("Install", "WantedBy") == "timers.target"

    sync_service_cfg = configparser.ConfigParser(interpolation=None)
    sync_service_cfg.read_string(sync_service_path.read_text(encoding="utf-8"))
    assert sync_service_cfg.get("Service", "Type") == "oneshot"
    assert sync_service_cfg.get("Service", "WorkingDirectory") == "/srv/daily-reading-list"
    assert "daily-reading-list sync-models" in sync_service_cfg.get("Service", "ExecStart")

    sync_timer_cfg = configparser.ConfigParser(interpolation=None)
    sync_timer_cfg.read_string(sync_timer_path.read_text(encoding="utf-8"))
    assert sync_timer_cfg.get("Timer", "OnCalendar") == "Sun *-*-* 06:00:00"
    assert sync_timer_cfg.get("Timer", "Persistent") == "true"
    assert sync_timer_cfg.get("Timer", "Unit") == "daily-reading-list-sync-models.service"
    assert sync_timer_cfg.get("Install", "WantedBy") == "timers.target"

    caddy_text = caddyfile_path.read_text(encoding="utf-8")
    assert "handle /pdfs/*" in caddy_text
    assert "root * /srv/daily-reading-list/output" in caddy_text
    assert "/srv/daily-reading-list/data" not in caddy_text
    assert "digests.sqlite3" not in caddy_text
    assert "file_server" in caddy_text
    assert "browse" not in caddy_text
    assert "reverse_proxy 127.0.0.1:8000" in caddy_text
    assert "basic_auth" not in caddy_text
    assert "X-Content-Type-Options" in caddy_text
    assert "Referrer-Policy" in caddy_text
    assert "X-Robots-Tag" in caddy_text
    assert "@dotfiles" in caddy_text

    env_text = env_example_path.read_text(encoding="utf-8")
    assert f"{OPENALEX_MAILTO_ENV_VAR}=" in env_text
    assert f"{ALERT_WEBHOOK_URL_ENV_VAR}=" in env_text
    assert "sk-" not in env_text

    readme_text = readme_path.read_text(encoding="utf-8")
    assert OPENALEX_MAILTO_ENV_VAR in readme_text
    assert ALERT_WEBHOOK_URL_ENV_VAR in readme_text
    assert "alcf-tokens login inference" in readme_text
    assert "daily-reading-list-web.service" in readme_text
    assert "daily-reading-list.timer" in readme_text
    assert "daily-reading-list profile create" in readme_text
