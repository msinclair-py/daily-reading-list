"""User-level macOS launchd scheduling and OS scheduler hook interface."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import os
from pathlib import Path
import plistlib
import re
import shutil
import subprocess
import tempfile
from typing import Any, Final, Protocol
import xml.parsers.expat

LAUNCHD_LABEL: Final[str] = "com.daily-reading-list.agent"
DEFAULT_SCHEDULE_HOUR: Final[int] = 7
DEFAULT_SCHEDULE_MINUTE: Final[int] = 0
_TIME_OF_DAY_PATTERN: Final[re.Pattern[str]] = re.compile(r"^([01]?\d|2[0-3]):([0-5]\d)$")
_STANDARD_MACOS_BIN_DIRS: Final[tuple[str, ...]] = (
    "/opt/homebrew/bin",
    "/usr/local/bin",
    "/usr/bin",
    "/bin",
    "/usr/sbin",
    "/sbin",
)


class OsHooks(Protocol):
    """OS boundary adapter for user-level macOS launchd management."""

    @property
    def launch_agents_dir(self) -> Path: ...

    def launchd_load(self, plist_path: Path, *, label: str) -> None: ...

    def launchd_unload(self, *, label: str) -> None: ...

    def launchd_is_loaded(self, *, label: str) -> bool: ...


LaunchctlRunner = Callable[[Sequence[str]], subprocess.CompletedProcess[str]]


def _default_launch_agents_dir(env: Mapping[str, str] | None = None) -> Path:
    configured_home = (env.get("HOME", "").strip() if env is not None else "")
    home_dir = Path(configured_home).expanduser() if configured_home else Path.home()
    return home_dir / "Library" / "LaunchAgents"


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
    if completed.returncode in (3, 113):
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
    """Production macOS `launchctl` implementation targeting the user's GUI domain."""

    def __init__(
        self,
        *,
        launch_agents_dir: Path | None = None,
        env: Mapping[str, str] | None = None,
        domain_target: str | None = None,
        launchctl_runner: LaunchctlRunner | None = None,
    ) -> None:
        self._launch_agents_dir = (
            launch_agents_dir
            if launch_agents_dir is not None
            else _default_launch_agents_dir(env)
        )
        self._domain_target = domain_target or f"gui/{os.getuid()}"
        self._run_launchctl: LaunchctlRunner = launchctl_runner or _default_launchctl_runner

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
        completed = self._run_launchctl(
            ("launchctl", "bootout", f"{self._domain_target}/{label}")
        )
        if completed.returncode in (0, 36) or _is_not_loaded_launchctl_result(completed):
            return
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


@dataclass(frozen=True)
class ScheduleStatus:
    """Observable installation, daily time, and loaded state for the scheduled launchd job."""

    label: str
    plist_path: Path
    installed: bool
    loaded: bool
    hour: int | None = None
    minute: int | None = None

    @property
    def scheduled_time(self) -> str | None:
        if self.hour is None or self.minute is None:
            return None
        return f"{self.hour:02d}:{self.minute:02d}"

    def format_summary(self) -> str:
        install_state = "installed" if self.installed else "not installed"
        load_state = "loaded" if self.loaded else "not loaded"
        time_display = (
            f"{self.scheduled_time} local time"
            if self.scheduled_time is not None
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
    configured_path = env["PATH"] if "PATH" in env else os.environ.get("PATH", "")
    found_uv = shutil.which("uv", path=configured_path or None)
    uv_executable = os.path.abspath(found_uv) if found_uv is not None else "uv"

    ordered_dirs: list[str] = []
    if uv_executable != "uv":
        ordered_dirs.append(str(Path(uv_executable).parent))
    for segment in configured_path.split(":"):
        cleaned = segment.strip()
        if cleaned and cleaned not in ordered_dirs:
            ordered_dirs.append(cleaned)
    for standard_dir in _STANDARD_MACOS_BIN_DIRS:
        if standard_dir not in ordered_dirs:
            ordered_dirs.append(standard_dir)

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


def _validate_schedule_clock(hour: int, minute: int) -> None:
    if isinstance(hour, bool) or not (0 <= hour <= 23):
        msg = "Schedule hour must be an integer between 0 and 23."
        raise ValueError(msg)
    if isinstance(minute, bool) or not (0 <= minute <= 59):
        msg = "Schedule minute must be an integer between 0 and 59."
        raise ValueError(msg)


def parse_schedule_time(raw: str) -> tuple[int, int]:
    """Parse a 24-hour HH:MM (or H:MM) local schedule string into (hour, minute)."""
    match = _TIME_OF_DAY_PATTERN.match(raw)
    if match is None:
        msg = f"Invalid schedule time '{raw}'; expected 24-hour HH:MM between 00:00 and 23:59."
        raise ValueError(msg)
    hour = int(match.group(1))
    minute = int(match.group(2))
    _validate_schedule_clock(hour, minute)
    return hour, minute


def _plist_path_for(os_hooks: OsHooks) -> Path:
    return os_hooks.launch_agents_dir / f"{LAUNCHD_LABEL}.plist"


def _extract_plist_clock(plist_path: Path) -> tuple[int, int]:
    try:
        raw_plist = plistlib.loads(plist_path.read_bytes())
    except (plistlib.InvalidFileException, xml.parsers.expat.ExpatError) as exc:
        msg = f"Corrupted launchd plist at '{plist_path}': {exc}"
        raise ValueError(msg) from exc

    if not isinstance(raw_plist, dict):
        msg = f"Invalid launchd plist root in '{plist_path}'."
        raise ValueError(msg)

    interval = raw_plist.get("StartCalendarInterval")
    if isinstance(interval, list) and len(interval) == 1:
        interval = interval[0]
    if not isinstance(interval, dict):
        msg = f"Missing StartCalendarInterval dictionary in '{plist_path}'."
        raise ValueError(msg)

    raw_hour = interval.get("Hour")
    raw_minute = interval.get("Minute")
    if not isinstance(raw_hour, int) or not isinstance(raw_minute, int):
        msg = f"StartCalendarInterval in '{plist_path}' must define integer Hour and Minute."
        raise ValueError(msg)
    _validate_schedule_clock(raw_hour, raw_minute)
    return raw_hour, raw_minute


def install_launchd_schedule(
    *,
    workspace_dir: Path,
    env: Mapping[str, str],
    os_hooks: OsHooks,
    hour: int = DEFAULT_SCHEDULE_HOUR,
    minute: int = DEFAULT_SCHEDULE_MINUTE,
) -> ScheduleStatus:
    """Write a user-level launchd plist targeting the uv-managed runner and load it via os_hooks."""
    _validate_schedule_clock(hour, minute)
    uv_executable, runtime_path = _resolve_uv_and_path(env)
    logs_dir = workspace_dir / "data" / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    stdout_path = logs_dir / "daily-reading-list.stdout.log"
    stderr_path = logs_dir / "daily-reading-list.stderr.log"

    plist_payload: dict[str, Any] = {
        "Label": LAUNCHD_LABEL,
        "ProgramArguments": [
            uv_executable,
            "run",
            "--directory",
            str(workspace_dir),
            "daily-reading-list",
            "run",
        ],
        "WorkingDirectory": str(workspace_dir),
        "StartCalendarInterval": {
            "Hour": hour,
            "Minute": minute,
        },
        "StandardOutPath": str(stdout_path),
        "StandardErrorPath": str(stderr_path),
        "EnvironmentVariables": {
            "PATH": runtime_path,
            "PYDANTIC_AI_NO_BANNER": "1",
            "UV_NO_PROGRESS": "1",
        },
    }
    plist_bytes = plistlib.dumps(plist_payload, fmt=plistlib.FMT_XML, sort_keys=True)
    plist_path = _plist_path_for(os_hooks)
    previous_bytes = plist_path.read_bytes() if plist_path.is_file() else None
    _atomic_write_bytes(plist_path, plist_bytes)
    try:
        os_hooks.launchd_load(plist_path, label=LAUNCHD_LABEL)
    except BaseException:
        if previous_bytes is None:
            plist_path.unlink(missing_ok=True)
        else:
            _atomic_write_bytes(plist_path, previous_bytes)
        raise

    return inspect_launchd_schedule(os_hooks=os_hooks)


def inspect_launchd_schedule(*, os_hooks: OsHooks) -> ScheduleStatus:
    """Report whether the launchd plist is installed, its configured time, and loaded state."""
    plist_path = _plist_path_for(os_hooks)
    installed = plist_path.is_file()
    hour: int | None = None
    minute: int | None = None
    if installed:
        hour, minute = _extract_plist_clock(plist_path)
    loaded = os_hooks.launchd_is_loaded(label=LAUNCHD_LABEL)
    return ScheduleStatus(
        label=LAUNCHD_LABEL,
        plist_path=plist_path,
        installed=installed,
        loaded=loaded,
        hour=hour,
        minute=minute,
    )


def uninstall_launchd_schedule(*, os_hooks: OsHooks) -> ScheduleStatus:
    """Unload the scheduled job via os_hooks and delete the plist idempotently."""
    os_hooks.launchd_unload(label=LAUNCHD_LABEL)
    plist_path = _plist_path_for(os_hooks)
    plist_path.unlink(missing_ok=True)
    return inspect_launchd_schedule(os_hooks=os_hooks)
