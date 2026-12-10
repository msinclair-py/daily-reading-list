"""User-level macOS launchd scheduling and OS scheduler hook interface."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import contextlib
from dataclasses import dataclass
import os
from pathlib import Path
import plistlib
import re
import shutil
import subprocess
import tempfile
import time
from typing import Any, Final, Protocol
import xml.parsers.expat

LAUNCHD_LABEL: Final[str] = "com.daily-reading-list.agent"
_TIME_OF_DAY_PATTERN: Final[re.Pattern[str]] = re.compile(r"^([01]?\d|2[0-3]):([0-5]\d)$")
_STANDARD_MACOS_BIN_DIRS: Final[tuple[str, ...]] = (
    "/opt/homebrew/bin",
    "/usr/local/bin",
    "/usr/bin",
    "/bin",
    "/usr/sbin",
    "/sbin",
)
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


@dataclass(frozen=True)
class ScheduleTime:
    """Validated 24-hour local daily run time (HH:MM) for launchd StartCalendarInterval."""

    hour: int = 7
    minute: int = 0

    def __post_init__(self) -> None:
        if isinstance(self.hour, bool) or not (0 <= self.hour <= 23):
            msg = "Schedule hour must be an integer between 0 and 23."
            raise ValueError(msg)
        if isinstance(self.minute, bool) or not (0 <= self.minute <= 59):
            msg = "Schedule minute must be an integer between 0 and 59."
            raise ValueError(msg)

    @classmethod
    def parse(cls, raw: str) -> ScheduleTime:
        """Parse a 24-hour HH:MM (or H:MM) local schedule string."""
        match = _TIME_OF_DAY_PATTERN.match(raw)
        if match is None:
            msg = f"Invalid schedule time '{raw}'; expected 24-hour HH:MM between 00:00 and 23:59."
            raise ValueError(msg)
        return cls(hour=int(match.group(1)), minute=int(match.group(2)))

    def to_calendar_interval(self) -> dict[str, int]:
        return {"Hour": self.hour, "Minute": self.minute}

    def __str__(self) -> str:
        return f"{self.hour:02d}:{self.minute:02d}"


DEFAULT_SCHEDULE_TIME: Final[ScheduleTime] = ScheduleTime(7, 0)


class OsHooks(Protocol):
    """OS boundary adapter for user-level macOS launchd management and desktop alerts."""

    @property
    def launch_agents_dir(self) -> Path: ...

    def launchd_load(self, plist_path: Path, *, label: str) -> None: ...

    def launchd_unload(self, *, label: str) -> None: ...

    def launchd_is_loaded(self, *, label: str) -> bool: ...

    def notify_failure(self, *, title: str, message: str) -> None: ...


LaunchctlRunner = Callable[[Sequence[str]], subprocess.CompletedProcess[str]]


def _resolve_home_dir(env: Mapping[str, str] | None = None) -> Path:
    configured_home = env.get("HOME", "").strip() if env is not None else ""
    return Path(configured_home).expanduser() if configured_home else Path.home()


def _default_launch_agents_dir(env: Mapping[str, str] | None = None) -> Path:
    return _resolve_home_dir(env) / "Library" / "LaunchAgents"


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


class LaunchctlOsHooks:
    """Production macOS `launchctl` and `osascript` desktop alert implementation."""

    def __init__(
        self,
        *,
        launch_agents_dir: Path | None = None,
        env: Mapping[str, str] | None = None,
        domain_target: str | None = None,
        launchctl_runner: LaunchctlRunner | None = None,
        notification_runner: LaunchctlRunner | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._launch_agents_dir = (
            launch_agents_dir
            if launch_agents_dir is not None
            else _default_launch_agents_dir(env)
        )
        self._env = env
        self._domain_target = domain_target or f"gui/{os.getuid()}"
        self._run_launchctl: LaunchctlRunner = launchctl_runner or _default_launchctl_runner
        self._notification_runner = notification_runner
        self._sleep = sleep_fn

    @property
    def launch_agents_dir(self) -> Path:
        return self._launch_agents_dir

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
        if self._notification_runner is not None:
            with contextlib.suppress(OSError, subprocess.SubprocessError):
                self._notification_runner(
                    ("osascript", "-e", _APPLESCRIPT_DISPLAY_NOTIFICATION, "--", title, message)
                )
            return

        search_path = (
            self._env["PATH"]
            if (self._env is not None and "PATH" in self._env)
            else os.environ.get("PATH")
        )
        osascript_bin = shutil.which("osascript", path=search_path)
        if osascript_bin is None:
            return
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            subprocess.run(
                [osascript_bin, "-e", _APPLESCRIPT_DISPLAY_NOTIFICATION, "--", title, message],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                check=False,
                timeout=10.0,
            )


@dataclass(frozen=True)
class ScheduleStatus:
    """Observable installation, daily time, and loaded state for the scheduled launchd job."""

    label: str
    plist_path: Path
    installed: bool
    loaded: bool
    schedule_time: ScheduleTime | None = None

    def format_summary(self) -> str:
        install_state = "installed" if self.installed else "not installed"
        load_state = "loaded" if self.loaded else "not loaded"
        time_display = (
            f"{self.schedule_time} local time"
            if self.schedule_time is not None
            else "not configured"
        )
        return "\n".join(
            [
                f"Schedule status: {install_state} ({load_state})",
                f"Label: {self.label}",
                f"Daily run time: {time_display}",
                f"Plist: {self.plist_path}",
            ]
        )


def _resolve_uv_and_path(env: Mapping[str, str]) -> tuple[str, str]:
    configured_path = env.get("PATH", "")
    user_local_bin = str(_resolve_home_dir(env) / ".local" / "bin")

    candidate_dirs: list[str] = []
    for segment in configured_path.split(":"):
        cleaned = segment.strip()
        if cleaned and cleaned not in candidate_dirs:
            candidate_dirs.append(cleaned)
    for fallback_dir in (user_local_bin, *_STANDARD_MACOS_BIN_DIRS):
        if fallback_dir not in candidate_dirs:
            candidate_dirs.append(fallback_dir)

    search_path = ":".join(candidate_dirs)
    found_uv = shutil.which("uv", path=search_path) if search_path else None
    if found_uv is None:
        msg = (
            "Unable to locate the `uv` executable required for launchd scheduling. "
            "Ensure `uv` is installed and available on PATH."
        )
        raise RuntimeError(msg)

    uv_executable = os.path.abspath(found_uv)
    uv_parent = str(Path(uv_executable).parent)
    ordered_dirs = [uv_parent, *(d for d in candidate_dirs if d != uv_parent)]
    return uv_executable, ":".join(ordered_dirs)


def _atomic_write_bytes(target_path: Path, payload: bytes) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target_path.name}.",
        suffix=".tmp",
        dir=str(target_path.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
        os.replace(tmp_path, target_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _extract_plist_schedule_time(plist_path: Path) -> ScheduleTime:
    try:
        raw_plist = plistlib.loads(plist_path.read_bytes())
    except (plistlib.InvalidFileException, xml.parsers.expat.ExpatError) as exc:
        msg = f"Corrupted launchd plist at '{plist_path}': {exc}"
        raise ValueError(msg) from exc

    if not isinstance(raw_plist, dict):
        msg = f"Invalid launchd plist root in '{plist_path}'."
        raise ValueError(msg)

    interval = raw_plist.get("StartCalendarInterval")
    if not isinstance(interval, dict):
        msg = f"Missing StartCalendarInterval dictionary in '{plist_path}'."
        raise ValueError(msg)

    raw_hour = interval.get("Hour")
    raw_minute = interval.get("Minute")
    if not isinstance(raw_hour, int) or not isinstance(raw_minute, int):
        msg = f"StartCalendarInterval in '{plist_path}' must define integer Hour and Minute."
        raise ValueError(msg)
    return ScheduleTime(hour=raw_hour, minute=raw_minute)


class LaunchdScheduler:
    """Manages the user-level macOS launchd daily Digest schedule for a workspace."""

    def __init__(
        self,
        *,
        workspace_dir: Path,
        env: Mapping[str, str],
        os_hooks: OsHooks | None = None,
    ) -> None:
        self._workspace_dir = workspace_dir
        self._env = env
        self._os_hooks = os_hooks

    def _active_os_hooks(self) -> OsHooks:
        if self._os_hooks is None:
            self._os_hooks = LaunchctlOsHooks(env=self._env)
        return self._os_hooks

    def _plist_path(self) -> Path:
        return self._active_os_hooks().launch_agents_dir / f"{LAUNCHD_LABEL}.plist"

    def install(
        self,
        *,
        schedule_time: ScheduleTime = DEFAULT_SCHEDULE_TIME,
    ) -> ScheduleStatus:
        """Write a user-level launchd plist targeting the uv-managed runner and load it."""
        os_hooks = self._active_os_hooks()
        uv_executable, runtime_path = _resolve_uv_and_path(self._env)
        logs_dir = self._workspace_dir / "data" / "logs"
        logs_dir.mkdir(parents=True, exist_ok=True)

        stdout_path = logs_dir / "daily-reading-list.stdout.log"
        stderr_path = logs_dir / "daily-reading-list.stderr.log"

        plist_payload: dict[str, Any] = {
            "Label": LAUNCHD_LABEL,
            "ProgramArguments": [
                uv_executable,
                "run",
                "--directory",
                str(self._workspace_dir),
                "daily-reading-list",
                "run",
            ],
            "WorkingDirectory": str(self._workspace_dir),
            "StartCalendarInterval": schedule_time.to_calendar_interval(),
            "StandardOutPath": str(stdout_path),
            "StandardErrorPath": str(stderr_path),
            "EnvironmentVariables": {
                "PATH": runtime_path,
                "PYDANTIC_AI_NO_BANNER": "1",
                "UV_NO_PROGRESS": "1",
            },
        }
        plist_bytes = plistlib.dumps(plist_payload, fmt=plistlib.FMT_XML, sort_keys=True)
        plist_path = self._plist_path()
        previous_bytes = plist_path.read_bytes() if plist_path.is_file() else None
        was_loaded = (
            previous_bytes is not None and os_hooks.launchd_is_loaded(label=LAUNCHD_LABEL)
        )
        _atomic_write_bytes(plist_path, plist_bytes)
        try:
            os_hooks.launchd_load(plist_path, label=LAUNCHD_LABEL)
        except BaseException:
            if previous_bytes is None:
                plist_path.unlink(missing_ok=True)
            else:
                _atomic_write_bytes(plist_path, previous_bytes)
                if was_loaded and not os_hooks.launchd_is_loaded(label=LAUNCHD_LABEL):
                    with contextlib.suppress(Exception):
                        os_hooks.launchd_load(plist_path, label=LAUNCHD_LABEL)
            raise

        return self.status()

    def status(self) -> ScheduleStatus:
        """Report whether the launchd plist is installed, its configured time, and loaded state."""
        os_hooks = self._active_os_hooks()
        plist_path = self._plist_path()
        installed = plist_path.is_file()
        configured_time = _extract_plist_schedule_time(plist_path) if installed else None
        loaded = os_hooks.launchd_is_loaded(label=LAUNCHD_LABEL)
        return ScheduleStatus(
            label=LAUNCHD_LABEL,
            plist_path=plist_path,
            installed=installed,
            loaded=loaded,
            schedule_time=configured_time,
        )

    def uninstall(self) -> ScheduleStatus:
        """Unload the scheduled job via os_hooks and delete the plist idempotently."""
        os_hooks = self._active_os_hooks()
        os_hooks.launchd_unload(label=LAUNCHD_LABEL)
        self._plist_path().unlink(missing_ok=True)
        return self.status()
