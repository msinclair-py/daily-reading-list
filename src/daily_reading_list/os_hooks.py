"""OS boundary protocol and macOS launchctl / osascript desktop alert adapter."""

from __future__ import annotations

import contextlib
import os
import shutil
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Final, Protocol

SubprocessRunner = Callable[[Sequence[str]], subprocess.CompletedProcess[str]]

_BOOTOUT_POLL_ATTEMPTS: Final[int] = 20
_BOOTOUT_POLL_SECONDS: Final[float] = 0.05
_LAUNCHCTL_EXIT_NO_SUCH_PROCESS: Final[int] = 3
_LAUNCHCTL_EXIT_TEARDOWN_IN_PROGRESS: Final[int] = 36
_LAUNCHCTL_EXIT_SERVICE_NOT_FOUND: Final[int] = 113
_APPLESCRIPT_DISPLAY_NOTIFICATION: Final[str] = (
    "on run argv\n"
    "display notification (item 2 of argv) with title (item 1 of argv)\n"
    "end run"
)


class OsHooks(Protocol):
    """OS boundary adapter for user-level macOS launchd management and desktop alerts."""

    @property
    def launch_agents_dir(self) -> Path: ...

    def launchd_load(self, plist_path: Path, *, label: str) -> None: ...

    def launchd_unload(self, *, label: str) -> None: ...

    def launchd_is_loaded(self, *, label: str) -> bool: ...

    def notify_failure(self, *, title: str, message: str) -> None: ...


def resolve_home_dir(env: Mapping[str, str] | None = None) -> Path:
    configured_home = env.get("HOME", "").strip() if env is not None else ""
    return Path(configured_home).expanduser() if configured_home else Path.home()


def _default_launch_agents_dir(env: Mapping[str, str] | None = None) -> Path:
    return resolve_home_dir(env) / "Library" / "LaunchAgents"


def _default_launchctl_runner(argv: Sequence[str]) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            list(argv),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError as exc:
        msg = (
            "`launchctl` was not found; `schedule` subcommands manage macOS launchd user agents "
            "(use standard `cron` on Linux)."
        )
        raise RuntimeError(msg) from exc


def _is_not_loaded_launchctl_result(completed: subprocess.CompletedProcess[str]) -> bool:
    if completed.returncode in (
        _LAUNCHCTL_EXIT_NO_SUCH_PROCESS,
        _LAUNCHCTL_EXIT_SERVICE_NOT_FOUND,
    ):
        return True
    combined = f"{completed.stderr}\n{completed.stdout}".lower()
    return (
        "could not find specified service" in combined
        or "could not find service" in combined
        or "no such process" in combined
    )


def _format_launchctl_failure(completed: subprocess.CompletedProcess[str]) -> str:
    return (
        completed.stderr.strip()
        or completed.stdout.strip()
        or f"exit code {completed.returncode}"
    )


class MacOsHooks:
    """Production macOS `launchctl` and `osascript` desktop alert adapter."""

    def __init__(
        self,
        *,
        launch_agents_dir: Path | None = None,
        env: Mapping[str, str] | None = None,
        domain_target: str | None = None,
        launchctl_runner: SubprocessRunner | None = None,
        notification_runner: SubprocessRunner | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._configured_launch_agents_dir = launch_agents_dir
        self._env = env
        self._configured_domain_target = domain_target
        self._run_launchctl: SubprocessRunner = launchctl_runner or _default_launchctl_runner
        self._run_notification: SubprocessRunner = (
            notification_runner or self._default_notification_runner
        )
        self._sleep = sleep_fn

    def _default_notification_runner(
        self,
        argv: Sequence[str],
    ) -> subprocess.CompletedProcess[str]:
        search_path = (
            self._env["PATH"]
            if (self._env is not None and "PATH" in self._env)
            else os.environ.get("PATH")
        )
        osascript_bin = shutil.which(argv[0], path=search_path)
        if osascript_bin is None:
            return subprocess.CompletedProcess(
                args=list(argv),
                returncode=0,
                stdout="",
                stderr="",
            )
        return subprocess.run(
            [osascript_bin, *argv[1:]],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
            timeout=10.0,
        )

    @property
    def launch_agents_dir(self) -> Path:
        if self._configured_launch_agents_dir is not None:
            return self._configured_launch_agents_dir
        return _default_launch_agents_dir(self._env)

    @property
    def _domain_target(self) -> str:
        if self._configured_domain_target is not None:
            return self._configured_domain_target
        return f"gui/{os.getuid()}"

    def launchd_load(self, plist_path: Path, *, label: str) -> None:
        self.launchd_unload(label=label)
        completed = self._run_launchctl(
            ("launchctl", "bootstrap", self._domain_target, str(plist_path))
        )
        if completed.returncode != 0:
            msg = f"Failed to load launchd agent '{label}' ({_format_launchctl_failure(completed)})."
            raise RuntimeError(msg)

    def launchd_unload(self, *, label: str) -> None:
        if not self.launchd_is_loaded(label=label):
            return
        completed = self._run_launchctl(
            ("launchctl", "bootout", f"{self._domain_target}/{label}")
        )
        if completed.returncode == 0 or _is_not_loaded_launchctl_result(completed):
            return
        if completed.returncode == _LAUNCHCTL_EXIT_TEARDOWN_IN_PROGRESS:
            for _ in range(_BOOTOUT_POLL_ATTEMPTS):
                if not self.launchd_is_loaded(label=label):
                    return
                self._sleep(_BOOTOUT_POLL_SECONDS)
            if not self.launchd_is_loaded(label=label):
                return
            msg = f"Timed out waiting for launchd agent '{label}' teardown to complete."
            raise RuntimeError(msg)
        msg = f"Failed to unload launchd agent '{label}' ({_format_launchctl_failure(completed)})."
        raise RuntimeError(msg)

    def launchd_is_loaded(self, *, label: str) -> bool:
        completed = self._run_launchctl(
            ("launchctl", "print", f"{self._domain_target}/{label}")
        )
        if completed.returncode == 0:
            return True
        if _is_not_loaded_launchctl_result(completed):
            return False
        msg = f"Failed to query launchd agent '{label}' ({_format_launchctl_failure(completed)})."
        raise RuntimeError(msg)

    def notify_failure(self, *, title: str, message: str) -> None:
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            self._run_notification(
                ("osascript", "-e", _APPLESCRIPT_DISPLAY_NOTIFICATION, "--", title, message)
            )


LaunchctlOsHooks = MacOsHooks

__all__ = [
    "LaunchctlOsHooks",
    "MacOsHooks",
    "OsHooks",
    "SubprocessRunner",
    "resolve_home_dir",
]
