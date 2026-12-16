from __future__ import annotations

import os
import plistlib
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import pytest

from daily_reading_list import HarnessRunner
from daily_reading_list.cli import main
from daily_reading_list.scheduler import (
    LAUNCHD_LABEL,
    LaunchctlOsHooks,
    ScheduleTime,
)
from tests.support import (
    RecordingOsHooks,
    StubModelHarness,
    fetch_live_html,
    single_paper_arxiv_transport,
    write_workspace_configs,
)


def _create_fake_uv_env(
    base_dir: Path,
    *,
    in_user_local_bin: bool = False,
) -> tuple[Path, dict[str, str]]:
    home_dir = base_dir / "home"
    bin_dir = (home_dir / ".local" / "bin") if in_user_local_bin else (base_dir / "bin")
    bin_dir.mkdir(parents=True, exist_ok=True)
    fake_uv = bin_dir / "uv"
    fake_uv.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_uv.chmod(0o755)
    configured_path = "/usr/bin:/bin" if in_user_local_bin else str(bin_dir)
    return fake_uv, {"HOME": str(home_dir), "PATH": configured_path}


def _expected_program_arguments(uv_path: Path, workspace_dir: Path) -> list[str]:
    return [
        str(uv_path),
        "run",
        "--directory",
        str(workspace_dir.resolve()),
        "daily-reading-list",
        "run",
    ]


def test_schedule_install_writes_default_0700_launchd_plist_creates_log_dir_and_loads_via_os_hook(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    workspace_dir = tmp_path / "workspace"
    workspace_dir.mkdir()
    fake_uv, base_env = _create_fake_uv_env(tmp_path, in_user_local_bin=True)

    os_hooks = RecordingOsHooks(launch_agents_dir=tmp_path / "LaunchAgents")
    runner = HarnessRunner(
        workspace_dir=workspace_dir,
        env={
            **base_env,
            "OPENAI_API_KEY": "sk-top-secret-must-not-appear-in-plist",
        },
        os_hooks=os_hooks,
    )

    exit_code = main(("schedule", "install"), runner=runner)
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "07:00" in captured.out
    assert "installed" in captured.out.lower()

    assert len(os_hooks.load_calls) == 1
    loaded_label, plist_path = os_hooks.load_calls[0]
    assert plist_path.parent == os_hooks.launch_agents_dir
    assert plist_path.name == f"{loaded_label}.plist"
    assert plist_path.is_file()
    assert loaded_label in os_hooks.loaded_labels

    raw_plist_bytes = plist_path.read_bytes()
    assert b"sk-top-secret-must-not-appear-in-plist" not in raw_plist_bytes
    plist_data = plistlib.loads(raw_plist_bytes)

    assert plist_data["Label"] == loaded_label
    assert plist_data["WorkingDirectory"] == str(workspace_dir.resolve())
    assert plist_data["ProgramArguments"] == _expected_program_arguments(fake_uv, workspace_dir)
    assert plist_data["StartCalendarInterval"] == {"Hour": 7, "Minute": 0}

    stdout_log = Path(plist_data["StandardOutPath"])
    stderr_log = Path(plist_data["StandardErrorPath"])
    assert stdout_log.is_relative_to(workspace_dir.resolve() / "data")
    assert stderr_log.is_relative_to(workspace_dir.resolve() / "data")
    assert stdout_log != stderr_log
    assert stdout_log.parent.is_dir()
    assert stderr_log.parent.is_dir()

    env_vars = plist_data["EnvironmentVariables"]
    assert str(fake_uv.parent) in env_vars["PATH"].split(":")
    assert "OPENAI_API_KEY" not in env_vars


def test_custom_schedule_time_validation_rollback_and_status_reporting(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    workspace_dir = tmp_path / "workspace"
    workspace_dir.mkdir()
    _, env = _create_fake_uv_env(tmp_path)

    @dataclass
    class ControllableOsHooks(RecordingOsHooks):
        fail_next_load: bool = False

        def launchd_load(self, plist_path: Path, *, label: str) -> None:
            # Mirror LaunchctlOsHooks unloading any existing instance prior to bootstrap
            self.launchd_unload(label=label)
            if self.fail_next_load:
                self.fail_next_load = False
                msg = "simulated launchctl bootstrap failure"
                raise RuntimeError(msg)
            super().launchd_load(plist_path, label=label)

    os_hooks = ControllableOsHooks(launch_agents_dir=tmp_path / "LaunchAgents")
    runner = HarnessRunner(workspace_dir=workspace_dir, env=env, os_hooks=os_hooks)

    # Fresh status before installation
    assert main(("schedule", "status"), runner=runner) == 0
    initial_out = capsys.readouterr().out
    assert "not installed" in initial_out.lower()
    assert "not loaded" in initial_out.lower()
    assert "not configured" in initial_out.lower()
    initial_status = runner.scheduler.status()
    assert initial_status.installed is False
    assert initial_status.loaded is False
    assert initial_status.schedule_time is None

    # Failed load on fresh install must not leave an unbootstrapped plist behind
    os_hooks.fail_next_load = True
    with pytest.raises(RuntimeError, match="simulated launchctl bootstrap failure"):
        main(("schedule", "install", "--time", "18:45"), runner=runner)
    assert runner.scheduler.status().installed is False
    assert runner.scheduler.status().loaded is False

    # Install custom 18:45 schedule
    assert main(("schedule", "install", "--time", "18:45"), runner=runner) == 0
    capsys.readouterr()

    assert main(("schedule", "status"), runner=runner) == 0
    installed_out = capsys.readouterr().out
    assert "Schedule status: installed (loaded)" in installed_out
    assert "18:45" in installed_out

    # Update schedule to single-digit hour 6:05 -> formatted 06:05
    assert main(("schedule", "install", "--time", "6:05"), runner=runner) == 0
    capsys.readouterr()
    updated_status = runner.scheduler.status()
    assert updated_status.installed is True
    assert updated_status.loaded is True
    assert updated_status.schedule_time == ScheduleTime(hour=6, minute=5)
    assert str(updated_status.schedule_time) == "06:05"
    assert plistlib.loads(updated_status.plist_path.read_bytes())["StartCalendarInterval"] == {
        "Hour": 6,
        "Minute": 5,
    }

    # Failed load when updating an active schedule restores both the 06:05 plist and loaded state
    os_hooks.fail_next_load = True
    with pytest.raises(RuntimeError, match="simulated launchctl bootstrap failure"):
        main(("schedule", "install", "--time", "22:15"), runner=runner)
    rolled_back_status = runner.scheduler.status()
    assert rolled_back_status.schedule_time == ScheduleTime(hour=6, minute=5)
    assert rolled_back_status.loaded is True

    # External unload while plist remains on disk reports installed + 06:05 + not loaded
    os_hooks.loaded_labels.clear()
    assert main(("schedule", "status"), runner=runner) == 0
    unloaded_out = capsys.readouterr().out
    assert "Schedule status: installed (not loaded)" in unloaded_out
    assert "06:05" in unloaded_out

    # Invalid CLI --time values and out-of-range ScheduleTime values are rejected
    for bad_time in ("24:00", "25:00", "07:60", "7:5", "-01:00", "07:+5", "7am", ""):
        with pytest.raises(SystemExit) as exc_info:
            main(("schedule", "install", "--time", bad_time), runner=runner)
        assert exc_info.value.code == 2
    capsys.readouterr()

    for bad_hour, bad_minute in ((24, 0), (-1, 0), (7, 60), (7, -1), (True, 0), (7, False)):
        with pytest.raises(ValueError):
            ScheduleTime(hour=bad_hour, minute=bad_minute)


def test_schedule_uninstall_unloads_removes_plist_and_succeeds_idempotently(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    workspace_dir = tmp_path / "workspace"
    workspace_dir.mkdir()
    _, env = _create_fake_uv_env(tmp_path)
    os_hooks = RecordingOsHooks(launch_agents_dir=tmp_path / "LaunchAgents")
    runner = HarnessRunner(workspace_dir=workspace_dir, env=env, os_hooks=os_hooks)

    assert main(("schedule", "install", "--time", "07:30"), runner=runner) == 0
    capsys.readouterr()
    plist_path = os_hooks.launch_agents_dir / f"{LAUNCHD_LABEL}.plist"
    assert plist_path.is_file()
    assert LAUNCHD_LABEL in os_hooks.loaded_labels

    # First uninstall unloads and deletes plist
    assert main(("schedule", "uninstall"), runner=runner) == 0
    uninstall_out = capsys.readouterr().out
    assert "Schedule status: not installed (not loaded)" in uninstall_out
    assert not plist_path.exists()
    assert LAUNCHD_LABEL not in os_hooks.loaded_labels
    assert os_hooks.unload_calls == [LAUNCHD_LABEL]

    post_status = runner.scheduler.status()
    assert post_status.installed is False
    assert post_status.loaded is False
    assert post_status.schedule_time is None

    # Second uninstall when already removed succeeds idempotently
    assert main(("schedule", "uninstall"), runner=runner) == 0
    repeat_out = capsys.readouterr().out
    assert "Schedule status: not installed (not loaded)" in repeat_out

    # Orphaned in-memory launchd job without plist on disk is still unloaded cleanly
    os_hooks.loaded_labels.add(LAUNCHD_LABEL)
    assert runner.scheduler.status().loaded is True
    assert runner.scheduler.status().installed is False
    assert main(("schedule", "uninstall"), runner=runner) == 0
    capsys.readouterr()
    assert runner.scheduler.status().loaded is False


def test_launchctl_os_hooks_drives_gui_domain_bootstrap_print_and_bootout_via_harness_seam(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    workspace_dir = tmp_path / "workspace"
    workspace_dir.mkdir()
    _, env = _create_fake_uv_env(tmp_path)
    launch_agents_dir = tmp_path / "LaunchAgents"
    expected_plist = launch_agents_dir / f"{LAUNCHD_LABEL}.plist"

    emitted_commands: list[tuple[str, ...]] = []
    bootstrapped_services: set[str] = set()
    tearing_down_reads_remaining: dict[str, int] = {}

    def fake_launchctl(argv: Sequence[str]) -> subprocess.CompletedProcess[str]:
        cmd = tuple(argv)
        emitted_commands.append(cmd)
        subcmd = cmd[1]
        if subcmd == "bootstrap":
            domain, plist_arg = cmd[2], cmd[3]
            service_target = f"{domain}/{LAUNCHD_LABEL}"
            if (
                service_target in bootstrapped_services
                or tearing_down_reads_remaining.get(service_target, 0) > 0
            ):
                return subprocess.CompletedProcess(
                    args=list(cmd),
                    returncode=37,
                    stdout="",
                    stderr="Bootstrap failed: 37: Operation already in progress",
                )
            assert Path(plist_arg) == expected_plist
            assert Path(plist_arg).is_file()
            bootstrapped_services.add(service_target)
            return subprocess.CompletedProcess(args=list(cmd), returncode=0, stdout="", stderr="")
        if subcmd == "bootout":
            service_target = cmd[2]
            if service_target not in bootstrapped_services:
                # Simulate macOS Ventura+ exiting 5 (Input/output error) on unloaded labels
                return subprocess.CompletedProcess(
                    args=list(cmd),
                    returncode=5,
                    stdout="",
                    stderr="Boot-out failed: 5: Input/output error",
                )
            bootstrapped_services.remove(service_target)
            # Simulate asynchronous EINPROGRESS (36) teardown completing after two `print` polls
            tearing_down_reads_remaining[service_target] = 2
            return subprocess.CompletedProcess(
                args=list(cmd),
                returncode=36,
                stdout="",
                stderr="Boot-out failed: 36: Operation now in progress",
            )
        if subcmd == "print":
            service_target = cmd[2]
            remaining = tearing_down_reads_remaining.get(service_target, 0)
            if remaining > 0:
                tearing_down_reads_remaining[service_target] = remaining - 1
                return subprocess.CompletedProcess(
                    args=list(cmd),
                    returncode=0,
                    stdout=f"{service_target} = {{\n\tstate = shutting down\n}}\n",
                    stderr="",
                )
            if service_target in bootstrapped_services:
                return subprocess.CompletedProcess(
                    args=list(cmd),
                    returncode=0,
                    stdout=f"{service_target} = {{\n\tstate = waiting\n}}\n",
                    stderr="",
                )
            return subprocess.CompletedProcess(
                args=list(cmd),
                returncode=113,
                stdout="",
                stderr=f"Could not find service \"{LAUNCHD_LABEL}\" in domain for uid: 501",
            )
        msg = f"Unexpected launchctl command: {cmd}"
        raise AssertionError(msg)

    os_hooks = LaunchctlOsHooks(
        launch_agents_dir=launch_agents_dir,
        domain_target="gui/501",
        launchctl_runner=fake_launchctl,
        sleep_fn=lambda _seconds: None,
    )
    runner = HarnessRunner(workspace_dir=workspace_dir, env=env, os_hooks=os_hooks)

    # Initial install skips bootout when unloaded (avoiding Ventura+ error 5) and bootstraps
    assert main(("schedule", "install"), runner=runner) == 0
    assert "Schedule status: installed (loaded)" in capsys.readouterr().out
    assert ("launchctl", "bootstrap", "gui/501", str(expected_plist)) in emitted_commands

    # Re-installing waits for EINPROGRESS (36) teardown to complete before bootstrapping new time
    assert main(("schedule", "install", "--time", "09:15"), runner=runner) == 0
    reload_out = capsys.readouterr().out
    assert "Schedule status: installed (loaded)" in reload_out
    assert "09:15" in reload_out

    # Status queries launchctl print gui/501/<label>
    assert main(("schedule", "status"), runner=runner) == 0
    status_out = capsys.readouterr().out
    assert "Schedule status: installed (loaded)" in status_out
    assert ("launchctl", "print", f"gui/501/{LAUNCHD_LABEL}") in emitted_commands

    # Uninstall waits for EINPROGRESS teardown and deletes plist; repeating skips bootout cleanly
    assert main(("schedule", "uninstall"), runner=runner) == 0
    assert "Schedule status: not installed (not loaded)" in capsys.readouterr().out
    assert not expected_plist.exists()
    assert main(("schedule", "uninstall"), runner=runner) == 0
    assert "Schedule status: not installed (not loaded)" in capsys.readouterr().out


def test_unattended_run_invocation_executes_cleanly_without_tty_for_launchd_and_cron(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace_dir = tmp_path / "workspace"
    write_workspace_configs(
        workspace_dir,
        topics=[
            {
                "name": "Agentic Scientific Workflows",
                "intent": "Staged LLM workflows for scientific literature synthesis.",
                "keywords": ["scientific literature"],
            }
        ],
        models_config={
            "active_profile": "alcf-headless",
            "profiles": {
                "alcf-headless": {
                    "provider": "openai_compatible",
                    "model": "meta-llama/Llama-3.3-70B-Instruct",
                    "base_url": "https://inference-api.alcf.anl.gov/resource_server/sophia/vllm/v1",
                    "auth": {"type": "alcf_globus", "service": "inference"},
                }
            },
        },
    )

    fake_uv, base_env = _create_fake_uv_env(tmp_path)

    # Simulated `alcf-tokens` CLI asserting unattended child subprocesses receive /dev/null EOF
    # rather than inheriting a potentially blocking stdin descriptor.
    fake_alcf = fake_uv.parent / "alcf-tokens"
    fake_alcf.write_text(
        f"#!{sys.executable}\n"
        "import os, select, sys\n"
        "readable, _, _ = select.select([0], [], [], 0.2)\n"
        "if not readable or os.read(0, 1) != b'':\n"
        "    sys.stderr.write('inherited blocking stdin instead of /dev/null\\n')\n"
        "    sys.exit(1)\n"
        "sys.stdout.write('globus-headless-bearer-token\\n')\n",
        encoding="utf-8",
    )
    fake_alcf.chmod(0o755)

    os_hooks = RecordingOsHooks(launch_agents_dir=tmp_path / "LaunchAgents")
    headless_env = {**base_env, "PATH": f"{fake_uv.parent}:/usr/bin:/bin"}
    stub_model = StubModelHarness()
    runner = HarnessRunner(
        workspace_dir=workspace_dir,
        env=headless_env,
        http_transport=single_paper_arxiv_transport(
            arxiv_id="2612.90001",
            title="Headless Scheduled Scientific Literature Synthesis",
        ),
        model_resolver=stub_model.resolve,
        clock=lambda: datetime(2026, 12, 9, 12, 0, tzinfo=UTC),
        os_hooks=os_hooks,
    )

    assert main(("schedule", "install"), runner=runner) == 0
    plist_path = os_hooks.launch_agents_dir / f"{LAUNCHD_LABEL}.plist"
    plist_data = plistlib.loads(plist_path.read_bytes())

    # Identical runner invocation works in both macOS launchd ProgramArguments and standard cron
    program_args = plist_data["ProgramArguments"]
    assert program_args == _expected_program_arguments(fake_uv, workspace_dir)
    cli_subcommand_args = tuple(program_args[program_args.index("daily-reading-list") + 1 :])
    assert cli_subcommand_args == ("run",)

    stdout_log_path = Path(plist_data["StandardOutPath"])
    stderr_log_path = Path(plist_data["StandardErrorPath"])

    # Execute `run` with non-TTY stdout/stderr log files and an open unread pipe on OS fd 0
    read_fd, write_fd = os.pipe()
    saved_fd0 = os.dup(0)
    try:
        os.dup2(read_fd, 0)
        with (
            open(os.devnull, encoding="utf-8") as devnull_in,
            stdout_log_path.open("w", encoding="utf-8") as stdout_log,
            stderr_log_path.open("w", encoding="utf-8") as stderr_log,
        ):
            monkeypatch.setattr(sys, "stdin", devnull_in)
            monkeypatch.setattr(sys, "stdout", stdout_log)
            monkeypatch.setattr(sys, "stderr", stderr_log)
            assert not sys.stdin.isatty()
            assert not sys.stdout.isatty()
            assert not sys.stderr.isatty()

            run_exit = main(cli_subcommand_args, runner=runner)
    finally:
        os.dup2(saved_fd0, 0)
        os.close(saved_fd0)
        os.close(read_fd)
        os.close(write_fd)

    assert run_exit == 0
    assert "\x1b[" not in stdout_log_path.read_text(encoding="utf-8")
    assert stderr_log_path.read_text(encoding="utf-8") == ""
    rendered_html = fetch_live_html(workspace_dir, runner=runner)
    assert "Headless Scheduled Scientific Literature Synthesis" in rendered_html

    # Detached setsid() subprocess (no controlling /dev/tty, no TERM) executes CLI cleanly
    detached = subprocess.run(
        [sys.executable, "-m", "daily_reading_list", "profile", "list"],
        cwd=workspace_dir,
        env={
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src"),
        },
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        start_new_session=True,
        check=False,
    )
    assert detached.returncode == 0
    assert "\x1b[" not in detached.stdout
    assert detached.stderr == ""
